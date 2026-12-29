# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The conjecture pipeline: externally proposed claims, machine-adjudicated.

A conjecture is a claim stated by someone other than the analyzer: a human in
a review, or a model acting as a hypothesis generator. It enters as
`conjectured`, and the verifier decides what it becomes: `holds (n=…)` with
seeded probing, or `falsified` with the counterexample kept. The proposer
never adjudicates its own claims.

Laws are written over the function name `f` and its parameter names, with any
extra free names treated as auxiliary real variables (sampled alongside the
inputs):

    Conjecture("odd", lhs="f(-x)", rhs="-f(x)", relation="==")
    Conjecture("bounded", lhs="min(x)", rhs="f(x, alpha)", relation="<=")
    Conjecture("shift", lhs="f(x + c)", rhs="f(x) + c", relation="==")

Expressions are validated against an AST whitelist before evaluation:
arithmetic, the comparisons the relation handles, the grammar's own
functions, and calls to the functions the claim names. A dotted name in
a claim (`let g = numpy.mean`) resolves to that function, which runs in
the same way as importing it and calling it directly would, except that
a name reaching a refused module (os, subprocess, builtins and the
others `_claim_reach` lists) is refused. A binding into third-party code
whose effects mathema cannot establish runs and carries a warning
naming it.
"""
from __future__ import annotations

from ._signatures import module_scope
import ast
import contextvars
import functools
import cmath as _cmath
import inspect
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable
from dataclasses import replace as _dc_replace

from ._annotation_text import int_completed as _int_completed
from . import _exits, _shapes, families, routes
from ._math_vocab import _D_AT_SENTINEL, MATH_CONSTANTS
from .analysis import SourceUnavailable, effective_facts, hydrated
from .grammar import (Domain, InvalidDomain, NoRelation,
                      is_missing, extract_assuming_clause,
                      extract_diff_fraction_sugar, extract_let_bindings,
                      extract_outcome_clause, _split_top_level,
                      is_reserved, normalize,
                      parse_domain_safety, parse_raises, split_quantifier,
                      split_membership, split_relation_chain,
                      unexpanded_prime_message,
                      UnreadableSpelling)
from . import linalg
from ._scan import _split_commas, blank_strings, mask_strings, unmask_strings
from ._float_text import exact_literal_text, overlong_literals
from ._float_rational import exact_rational as _exact_rational
from .domain import DuplicateBinding
from .domain import operational_domain as _operational_domain
from . import _conditioning
from ._allowance import (ABSOLUTE, exact_side_at, float_miss, largest_miss,
                         reference_side, relation_within)
from . import _corrections
from ._exact_side import F_CALL, exact_sides, f_slot
from ._stream import Counted as _Counted
from contextvars import ContextVar as _ContextVar
from .corroboration import unrun_witness_meta, witness_was_run
from ._tolerance import ToleranceKind, written_tolerance
from ._tolerance import number_text as _number_text
from .probing import (ComplexResult, _close, _fmt, _fmt_coordinate,
                      _prepare_sampling, string_domain_hint,
                      _probe_density, _sampling_shorthand, _synth,
                      _synth_dict, complex_is_a_raise, holds_inf,
                      classified, holds_nan, inputs_missing, missing_class,
                      same_infinity,
                      is_complex_value, ordering_shortfall,
                      quiet_while_probing, relation_holds_elementwise,
                      values_differ)
from .records import (_EXC_TYPES, Probe, PseudoInfinity, classify_verdict,
                      statement_text)
from .symbolic import (mentions_matrix_ops, try_prove, try_prove_matrix,
                       try_prove_raises)
from .runtime_types import SEQUENCE_KINDS
from ._signatures import callable_signature


def _numeric_literal(node: ast.AST):
    """(True, value) for a bare numeric literal or its negation ("-1"
    parses as UnaryOp(USub, Constant(1)), not a single negative
    Constant); (False, None) for anything else."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        ok, v = _numeric_literal(node.operand)
        if not ok:
            return False, None
        return True, (-v if isinstance(node.op, ast.USub) else v)
    if (isinstance(node, ast.Constant) and not isinstance(node.value, bool)
            and isinstance(node.value, (int, float))):
        return True, node.value
    return False, None   # a complex literal never pins a real domain


def _inferred_literal_domain(text: str, sig_params: list) -> dict:
    """Every f(...) call anywhere in text (a claim's own lhs/rhs, or a
    raises() call source) whose argument at a real parameter's own
    position is a plain numeric literal, mapped to a degenerate single-
    point domain for that parameter. Lets a claim like f(x, 0), a
    literal substituted directly into a guarded parameter's position,
    inform branch pruning about that parameter without a separate
    quantifier (for code in [0, 0], ...). An explicit domain always
    wins over an inferred one, applied by the caller."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return {}
    inferred: dict = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        for p, arg in zip(sig_params, node.args):
            ok, lit = _numeric_literal(arg)
            if ok:
                inferred[p] = (float(lit), float(lit))
    return inferred


def _constant_float(node) -> "float | None":
    """Intent:
        The float an argument written without any variable holds: a
        number, `nan`, `inf` (bare or as `math.nan`, `np.inf`),
        `float("nan")`, and `+`, `-`, `*`, `/` of these in float
        arithmetic (`inf - inf` is nan). None for anything else.
    """
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            try:
                return float(node.value)
            except OverflowError:
                return None
        return None
    if isinstance(node, ast.Name) and node.id in ("nan", "inf"):
        return float(node.id)
    if isinstance(node, ast.Attribute) and node.attr in ("nan", "inf") \
            and isinstance(node.value, ast.Name):
        return float(node.attr)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "float" and len(node.args) == 1 \
            and not node.keywords and isinstance(node.args[0], ast.Constant) \
            and isinstance(node.args[0].value, str):
        try:
            return float(node.args[0].value)
        except ValueError:
            return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,
                                                    (ast.USub, ast.UAdd)):
        inner = _constant_float(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _constant_float(node.left), _constant_float(node.right)
        if left is None or right is None:
            return None
        try:
            return {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                    ast.Mult: lambda a, b: a * b,
                    ast.Div: lambda a, b: a / b}[type(node.op)](left, right)
        except (ZeroDivisionError, OverflowError):
            return None
    return None


def _passes_nan(node) -> bool:
    """Whether an argument written without any variable is nan."""
    value = _constant_float(node)
    return value is not None and value != value


def _infinity_written(node, bound: frozenset = frozenset()) -> "float | None":
    """The infinity an argument written without any variable is (`inf`,
    `-inf`, `oo`, `float("inf")`, `1e309`), None for anything else. A
    name in `bound` is a variable of the claim (`for oo in [0, 1]`), not
    an infinity."""
    if isinstance(node, ast.Name) and node.id in bound:
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _infinity_written(node.operand, bound)
        return None if inner is None else (
            -inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.Name) and node.id == "oo":
        return math.inf
    value = _constant_float(node)
    return value if value is not None and math.isinf(value) else None


def _passes_infinity(node, bound: frozenset = frozenset()) -> bool:
    """Whether an argument written without any variable is an infinity,
    a name in `bound` being a variable."""
    return _infinity_written(node, bound) is not None


def _non_finite_passed(node, bound: frozenset = frozenset()) -> "float | None":
    """Intent:
        The infinity or nan an argument written without any variable (a
        name in `bound` is a variable) passes, evaluated whole over the
        claim's own functions and constants (`_restricted_eval`): `inf`
        for `abs(-inf)`, and for an argument whose evaluation
        overflows. None when the argument names a variable, cannot be
        evaluated, or passes a finite value (`min(inf, 1e200)` passes
        1e200).
    """
    from ._restricted_eval import evaluate
    if any(isinstance(n, ast.Name) and n.id in bound for n in ast.walk(node)):
        return None
    try:
        value = evaluate(node, {**_SAFE_FUNCS, **MATH_CONSTANTS})
    except OverflowError:
        return math.inf
    except Exception:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return value
    return None


def _passes_a_non_finite(text: str, bound: frozenset = frozenset()) -> bool:
    """Whether some `f(...)` call in `text` passes, as written, an
    argument that is None or whose value is an infinity or nan
    (`_non_finite_passed`)."""
    try:
        tree = ast.parse(text or "0", mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "f":
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                if isinstance(arg, ast.Constant) and arg.value is None \
                        or _non_finite_passed(arg, bound) is not None:
                    return True
    return False


def _reaches_a_non_finite(node, bound: frozenset = frozenset()) -> bool:
    """Intent:
        Whether an argument reaches a value that is not a finite real
        number through a part of it written without any variable (a
        name in `bound` is a variable): that part, evaluated over the
        claim's own functions and constants (`_restricted_eval`), is an
        infinity or nan, or overflows (`abs(-inf)`, `pi*inf`, `inf %
        2`, the `inf` in `y*inf`).
    """
    from ._restricted_eval import evaluate
    env = {**_SAFE_FUNCS, **MATH_CONSTANTS}
    for part in ast.walk(node):
        if not isinstance(part, ast.expr) or isinstance(part, ast.Constant) \
                and not isinstance(part.value, float):
            continue
        if any(isinstance(n, ast.Name) and n.id in bound for n in ast.walk(part)):
            continue
        try:
            value = evaluate(part, env)
        except OverflowError:
            return True
        except Exception:
            continue
        if isinstance(value, (float, complex)) and not _cmath.isfinite(value):
            return True
    return False


def _non_real_literal_args(text: str, bound: frozenset = frozenset()) -> list:
    """Intent:
        The source of every argument of an `f(...)` call in `text`, by
        position or keyword, that is the literal `None` or `...`, or is
        nan or an infinity as written (`nan`, `float("nan")`, `inf -
        inf`, `inf`, `-inf`; a name in `bound` is a variable, not an
        infinity). Derive reads each argument as a real symbol, so a
        call passing one of these is a call derive does not model.
    """
    try:
        tree = ast.parse(text or "0", mode="eval")
    except SyntaxError:
        return []
    found: list = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            if isinstance(arg, ast.Constant) and (
                    arg.value is None or arg.value is Ellipsis):
                found.append(ast.unparse(arg))
            elif _passes_nan(arg) or _passes_infinity(arg, bound) \
                    or _reaches_a_non_finite(arg, bound):
                found.append(ast.unparse(arg))
    return found


def _passes_a_named_value(node, bound: frozenset = frozenset()) -> bool:
    """Whether an argument is the literal `None`, or nan or an infinity
    as written, a name in `bound` being a variable."""
    return (isinstance(node, ast.Constant) and node.value is None
            or _passes_nan(node) or _passes_infinity(node, bound))


def _claim_variables(cj, facts) -> frozenset:
    """The names a claim reads as variables: the function's parameters
    and the names its domain binds."""
    return frozenset(facts.params or ()) | frozenset(cj.domain or {})


def _named_value_arguments(text: str, params: list,
                           bound: frozenset = frozenset()) -> "dict | None":
    """Intent:
        How the `f(...)` calls in `text` pass `None` or nan as written:
        `{param: [every argument some call passes for it]}` for each
        parameter some call passes one of them to. None when a call
        passes `...`, passes an argument where no named parameter takes
        it, or stars its arguments.
    """
    try:
        tree = ast.parse(text or "0", mode="eval")
    except SyntaxError:
        return None
    passed: dict = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) \
                or any(k.arg is None for k in node.keywords):
            return None
        pairs = [*zip(params, node.args),
                 *((k.arg, k.value) for k in node.keywords)]
        if len(node.args) > len(params):
            return None
        for p, arg in pairs:
            if isinstance(arg, ast.Constant) and arg.value is Ellipsis:
                return None
            if p not in params:
                return None
            passed.setdefault(p, []).append(arg)
    return {p: args for p, args in passed.items()
            if any(_passes_a_named_value(a, bound) for a in args)}


def _never_reads(fn, facts, param: str) -> bool:
    """Intent:
        Whether the source shows `fn`'s result cannot depend on what is
        passed for `param`: `fn` is a plain function with no wrapper
        and no decorator, `param` is an ordinary named parameter, its
        name appears nowhere in the body or in a default, and the body
        names none of `locals`, `vars`, `eval`, `exec`, `globals`,
        `dir`.
    """
    from ._examine import _project_source
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__") \
            or getattr(fn, "__mathema_facts__", None) is not None:
        return False
    try:
        tree = _project_source(fn)
    except Exception:
        return False
    if not isinstance(tree, ast.FunctionDef) or tree.decorator_list:
        return False
    named = {a.arg for a in (*tree.args.posonlyargs, *tree.args.args,
                             *tree.args.kwonlyargs)}
    if param not in named or param not in (facts.params or ()):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in (
                param, "locals", "vars", "eval", "exec", "globals", "dir"):
            return False
        if isinstance(node, (ast.Global, ast.Nonlocal)) \
                and param in node.names:
            return False
    return True


def _own_names(cj, fn) -> frozenset:
    """Intent:
        The names the claim calls that are the function under test
        itself (`g` in `g(nan, 0.5)` for a claim about `g`): those
        recorded in `cj.under_test`, and every `funcs` name bound to
        `fn` or to the function a wrapper of it wraps.
    """
    return frozenset(
        set(cj.under_test or ())
        | {n for n, v in (cj.funcs or {}).items()
           if v != n and _is_under_test(v, fn)})


def _spelled_as_f(text: str, names: frozenset) -> str:
    """`text` with every call to one of `names` written as a call to
    `f`, the rest as written."""
    if not text or not names:
        return text
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return text
    changed = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in names:
            node.func.id = "f"
            changed = True
    return ast.unparse(tree) if changed else text


def _with_own_name_as_f(ctx: "_ClaimContext", fn) -> "_ClaimContext":
    """Intent:
        `ctx` with each call of the function under test by its own name
        written as a call to `f` (`_own_names`), in the claim's sides,
        its links and its premises, and those names no longer counted
        among the other functions the claim calls. A call by its own
        name is the same call as `f(...)`, so the readings that look for
        `f(...)` read it too. `ctx` itself when the claim calls no such
        name.
    """
    cj = ctx.cj
    own = _own_names(cj, fn) & frozenset(ctx.extra or ())
    if not own:
        return ctx
    links = [(_spelled_as_f(a, own), r, _spelled_as_f(b, own))
             for a, r, b in (cj.links or [])]
    funcs = {n: v for n, v in (cj.funcs or {}).items() if n not in own}
    spelled = _dc_replace(cj, lhs=_spelled_as_f(cj.lhs, own),
                          rhs=_spelled_as_f(cj.rhs, own), links=links,
                          funcs=funcs,
                          under_test=frozenset(cj.under_test or ()) - own,
                          scope_bound=frozenset(cj.scope_bound or ()) - own)
    premises = None if ctx.assumption is None else [
        _premise_link_as_f(a, own) for a in ctx.assumption]
    return _dc_replace(ctx, cj=spelled, extra=frozenset(ctx.extra) - own,
                       assumption=premises)


def _premise_link_as_f(link, names: frozenset):
    """Intent:
        A premise link (`_parse_assuming_relation`, `_disjunction_link`)
        as a new link with every call by one of `names` written as a
        call to `f` (`_spelled_as_f`), in its sides and, for a link
        joined by `or`, in each link of every alternative. The new link
        is of the link's own type, every other attribute carried over
        unchanged, so it states the same relation over the same terms.
    """
    import copy
    import dataclasses
    changed: dict = {}
    for side in ("lhs", "rhs"):
        value = getattr(link, side, None)
        if isinstance(value, str):
            changed[side] = _spelled_as_f(value, names)
    if getattr(link, "disjuncts", None) is not None:
        changed["disjuncts"] = [[_premise_link_as_f(d, names) for d in alt]
                                for alt in link.disjuncts]
    if dataclasses.is_dataclass(link) and not isinstance(link, type):
        return dataclasses.replace(link, **changed)
    spelled = copy.copy(link)
    for key, value in changed.items():
        setattr(spelled, key, value)
    return spelled


def _named_value_call(ctx: "_ClaimContext", fn, facts, assumption, statement,
                      note):
    """Intent:
        The exact reading of a claim whose calls pass `None` or nan as
        written, a named value and not a real number. "unread" when
        every parameter given one is a parameter the function never
        reads (`_never_reads`): the result does not depend on it, and
        derive reads the rest of the claim as it does any other. A
        proven row when the claim binds a finite domain and visiting
        every point of it, each call run with the named value passed as
        itself (`_brute_force.brute_force_proof`), proves it. None
        otherwise: a call passing `...`, a claim over other functions,
        a literal with more digits than a double carries, or a sweep
        that does not prove it, which the probe decides.
    """
    cj = ctx.cj
    if ctx.extra or cj.negated or overlong_literals(cj.raw or ""):
        return None
    passed: dict = {}
    for text in (cj.lhs, cj.rhs or ""):
        found = _named_value_arguments(text, list(facts.params),
                                       _claim_variables(cj, facts))
        if found is None:
            return None
        for p, args in found.items():
            passed.setdefault(p, []).extend(args)
    if not passed:
        return None
    family = ctx.family
    if family is not None and families._routes_of(family).get("derive") is not None:
        return None
    if cj.relation in routes.examine_predicates() or cj.relation == "raises":
        return None
    if all(all(_passes_a_named_value(a, _claim_variables(cj, facts))
               for a in args)
           and _never_reads(fn, facts, p)
           for p, args in passed.items()):
        return "unread"
    from ._brute_force import brute_force_proof
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS, _with_timeout
    from .runtime_types import calling
    try:
        swept = _with_timeout(
            lambda: brute_force_proof(cj, calling(fn, facts), facts,
                                      ctx.cj_domain or {}, {},
                                      assumption=assumption or [],
                                      resolution=ctx.missing),
            EXTENSIVE_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    if swept is None or swept.status != "proven":
        return None
    mechanism = swept.meta.get("mathema.derive_route", "brute_force")
    capped = mechanism.endswith(":within_float64")
    _computation_line(ctx, facts, swept.meta)
    return Probe(cj.name, statement, "proven", sketch=swept.sketch,
                 note=(f"{note}; {swept.sketch}".lstrip("; ")
                       if capped else note),
                 condition=swept.quantifier, route=f"derive:{mechanism}",
                 meta=_provenance_meta(swept))


def _raise_read_at_named_values(ctx: "_ClaimContext", fn, facts):
    """Intent:
        The raise reading of a `raises` claim whose call passes `None`
        or nan as written. `try_prove_raises` reads the path to the
        raise with each parameter the call passes a literal holding
        exactly that literal, never a real number in its place, so a
        proven result is an exact reading at the value passed. None for
        any other claim: a negated one, one over other functions, or one
        of another relation.
    """
    cj = ctx.cj
    if cj.relation != "raises" or cj.negated or ctx.extra:
        return None
    return try_prove_raises(fn, facts, cj.lhs, cj.rhs or None,
                            domain=ctx.cj_domain, missing=ctx.missing)


def _names_in_text(text: str) -> set:
    """The bare names a claim expression reads (its variables, not the
    functions it calls)."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return set()
    called = {id(node.func) for node in ast.walk(tree)
              if isinstance(node, ast.Call)}
    return {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and id(node) not in called}


def _literal_call_args(text: str, sig_params: list,
                       varied: "set | None" = None,
                       bound: frozenset = frozenset()) -> dict:
    """`{param: value}` for every `f(...)` call argument, by position or
    keyword, that is a plain literal (or nan as written) for a real
    parameter: the call passes that value
    verbatim, so the parameter is FIXED to it, not synthesized. Unlike
    `_inferred_literal_domain` (numeric only, for branch pruning), this
    keeps every literal kind (a string `"nope"`, a `True`, a number, a
    list such as the empty `[]`) and its actual value, so both the sample and the counterexample witness
    show what the call really passed rather than a synthesized
    placeholder in a literal's slot. A parameter some other call passes
    as anything but a literal (`f(xs, y0) == f(xs, 0) + y0`) is still
    drawn: its name is added to `varied` when given, and left out of
    the result."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return {}
    fixed: dict = {}
    moving: set = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        for p, arg in [*zip(sig_params, node.args),
                       *((k.arg, k.value) for k in node.keywords
                         if k.arg in sig_params)]:
            if isinstance(arg, ast.Constant):
                fixed[p] = arg.value
            elif _passes_nan(arg):
                fixed[p] = math.nan
            elif _passes_infinity(arg, bound):
                fixed[p] = _infinity_written(arg, bound)
            elif _non_finite_passed(arg, bound) is not None:
                # `abs(-inf)`: the call passes the infinity it evaluates to
                fixed[p] = _non_finite_passed(arg, bound)
            elif isinstance(arg, (ast.List, ast.Tuple)):
                # a literal container (`f([])`, `f([1.0, 2.0])`) passes
                # that container verbatim
                try:
                    fixed[p] = ast.literal_eval(arg)
                except (ValueError, SyntaxError):
                    moving.add(p)
            else:
                moving.add(p)
    if varied is not None:
        varied.update(moving)
    return {p: v for p, v in fixed.items() if p not in moving}


def _passed_whole(text: str, sig_params: list, name: str) -> bool:
    """Whether some `f(...)` call in `text` passes the bare name `name`
    as f's own parameter of that name, by position or by keyword."""
    try:
        tree = ast.parse(text or "0", mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        for p, arg in zip(sig_params, node.args):
            if p == name and isinstance(arg, ast.Name) and arg.id == name:
                return True
        for k in node.keywords:
            if k.arg == name and isinstance(k.value, ast.Name) \
                    and k.value.id == name:
                return True
    return False


def _stated_sequences(fn, facts) -> frozenset:
    """Intent:
        The parameters of `fn` stated to be sequences: by an annotation
        (`list`, `tuple`, `Sequence[float]`, `np.ndarray`, `pd.Series`,
        a `Vec`/`Mat` marker) or by a runtime type, the signature's own
        or a claims-file entry's `runtime_types:`. A parameter the body
        merely iterates or indexes is not among them.
    """
    from .analysis import signature_kinds
    from .runtime_types import SEQUENCE_KINDS, adapter
    from .types import shapes_from_signature
    params = list(getattr(facts, "params", None) or ())
    out = set()
    if fn is not None:
        try:
            kinds = signature_kinds(fn, params)[0]
        except Exception:
            kinds = {}
        out |= {p for p, k in kinds.items() if k in SEQUENCE_KINDS}
        try:
            out |= set(shapes_from_signature(fn) or {})
        except Exception:
            pass
    for p, found in (getattr(facts, "runtime_types", None) or {}).items():
        if found and (found[0].kind in SEQUENCE_KINDS
                      or found[0].adapter == "list"):
            out.add(p)
    # a declared runtime type states a sequence even where its library is
    # not installed, so the claim still reads the domain per element
    for p, name in (getattr(facts, "declared_runtime_types", None)
                    or {}).items():
        named = adapter(name)
        if named is not None and named.kinds != frozenset({"table"}):
            out.add(p)
    return frozenset(out)


def _unavailable_runtime_types(facts, cj_domain: dict) -> list:
    """Intent:
        The runtime types, sorted, that a claims-file entry declares for
        parameters the claim binds and whose library is not installed
        here. The mathematics of such a claim is decided; any route that
        would run the code on these parameters is skipped, since nothing
        here can build the declared value.
    """
    from .runtime_types import adapter, installed
    out = set()
    for p, name in (getattr(facts, "declared_runtime_types", None)
                    or {}).items():
        named = adapter(name)
        if p in (cj_domain or {}) and named is not None \
                and not installed(named):
            out.add(named.name)
    return sorted(out)


def _not_run_words(names: list) -> str:
    """The note for a route not run because a declared runtime type's
    library is not installed."""
    shown = ", ".join(names)
    return (f"{shown} is not installed here, so the code is not run on it "
            f"and the computation is not decided")


def _bound_as_values(fn, facts, cj_domain: dict) -> list:
    """Intent:
        The parameters, sorted, that the body reads as sequences but
        whose sequence kind no annotation or runtime type states, and
        that the claim binds to a plain domain (a finite set or an
        interval, no `^n`, no language): the claim binds their values.
    """
    from .probing import _classify_bound
    stated = _stated_sequences(fn, facts)
    out = []
    for p, k in (getattr(facts, "param_kinds", None) or {}).items():
        bound = (cj_domain or {}).get(p)
        if (k not in SEQUENCE_KINDS or p in stated or bound is None
                or getattr(bound, "dims", ())
                or _classify_bound(bound) in ("language", "instances", "none")):
            continue
        out.append(p)
    return sorted(out)


def _bound_kinds(cj, kinds: dict, sig_params: list,
                 stated: "frozenset | None" = None) -> dict:
    """Intent:
        The kind each parameter of a claim is drawn as. A parameter the
        claim binds to a finite set, an interval or a number set takes
        values from that binding, drawn as values rather than as f's
        mapping or container kind, where f's kind cannot hold the
        binding's members: a mapping bound to numbers, a sequence the
        signature does not state to be one (`stated`, from
        `_stated_sequences`; a body that iterates or indexes a
        parameter makes it a sequence only by inference), or a stated
        sequence whose name the claim never passes whole to f
        (`f([triggers, "dependency"])` passes it as one element). A
        stated sequence passed whole keeps its kind, its binding read
        as its element domain; a language binding or a space (`[0,
        1]^n`) keeps the kind it names. `stated=None` reads every
        sequence kind as stated.
    """
    from .probing import _classify_bound
    from .runtime_types import SEQUENCE_KINDS
    out = dict(kinds)
    sides = [cj.lhs, cj.rhs, *[t for link in (cj.links or ())
                               for t in (link[0], link[2])]]
    for p, k in kinds.items():
        bound = (cj.domain or {}).get(p)
        if bound is None or getattr(bound, "dims", ()) \
                or _classify_bound(bound) in ("language", "instances", "none"):
            continue
        if k == "dict":
            out[p] = "unknown"
        elif k in SEQUENCE_KINDS and (
                (stated is not None and p not in stated)
                or not any(_passed_whole(t, sig_params, p)
                           for t in sides if t)):
            out[p] = "unknown"
    return out


def _yaml_safe_args(args) -> list:
    """Intent:
        A falsifying argument tuple as YAML-safe values a later run can
        replay exactly: numbers pass through, a complex value becomes
        its coordinate spelling, a set or frozenset becomes its members
        under a `set` or `frozenset` tag, a string holding a lone
        surrogate becomes its escaped spelling under an `escaped_str`
        tag, and sequences and mapping values recurse. A mapping with
        a key holding a lone surrogate, or with `escaped_str` as its
        only key, is stored under the `escaped_str` tag as the mapping
        with each string key in its escaped spelling, so no mapping is
        ever read back as an escaped string.
    """
    return [_yaml_safe_value(v) for v in args]


#: a lone surrogate: a code point from U+D800 to U+DFFF, which a Python
#: string may hold but no YAML text can spell
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")

#: one escape in an `escaped_str` spelling: a doubled backslash, or
#: `\\u` and four hex digits
_SURROGATE_ESCAPE = re.compile(r"\\(\\|u[0-9A-Fa-f]{4})")


def _escaped_str(text: str) -> str:
    """Intent:
        `text` with each backslash doubled and each lone surrogate
        written `\\uXXXX`, every other character standing as itself;
        the result holds no lone surrogate, and `_unescaped_str`
        reverses it.
    """
    return "".join(f"\\u{ord(ch):04X}" if 0xD800 <= ord(ch) <= 0xDFFF
                   else "\\\\" if ch == "\\" else ch
                   for ch in text)


def _decoded_escapes(text: str) -> "str | None":
    """Intent:
        The string `_escaped_str` spelled as `text`, or None when `text`
        is not such a spelling: a backslash not starting a doubled
        backslash or a `\\uXXXX` escape, or a `\\uXXXX` escape of a
        code point that is not a surrogate.
    """
    pieces, at = [], 0
    for m in _SURROGATE_ESCAPE.finditer(text):
        pieces.append(text[at:m.start()])
        esc = m.group(1)
        if esc != "\\" and not 0xD800 <= int(esc[1:], 16) <= 0xDFFF:
            return None
        pieces.append("\\" if esc == "\\" else chr(int(esc[1:], 16)))
        at = m.end()
    rest = text[at:]
    if "\\" in "".join(pieces[0::2]) + rest:
        return None
    return "".join(pieces) + rest


def _unescaped_str(text: str) -> "str | None":
    """Intent:
        The string `_escaped_str` spelled as `text` when it holds a lone
        surrogate (the only strings stored that way), else None.
    """
    out = _decoded_escapes(text)
    return out if out is not None and _LONE_SURROGATE.search(out) else None


def _escaped_mapping(v: dict) -> bool:
    """Intent:
        Whether a mapping witness is stored under the `escaped_str` tag:
        a string key holds a lone surrogate, or `escaped_str` is its
        only key.
    """
    return list(v) == ["escaped_str"] or any(
        isinstance(k, str) and _LONE_SURROGATE.search(k) for k in v)


def _yaml_safe_value(v):
    """One argument value in the spelling `_yaml_safe_args` stores."""
    if isinstance(v, str) and _LONE_SURROGATE.search(v):
        return {"escaped_str": _escaped_str(v)}
    if isinstance(v, complex) and not isinstance(v, (int, float)):
        # tagged, so a string witness that reads as a complex
        # number (`"j"`) can never be mistaken for one
        return {"complex": f"{v.real:g}{v.imag:+g}j"}
    if isinstance(v, (set, frozenset)):
        # members in a fixed order, so the same set is stored the same
        # way in every process whatever its iteration order
        members = sorted((_yaml_safe_value(m) for m in v),
                         key=lambda m: (type(m).__name__, repr(m)))
        return {"frozenset" if isinstance(v, frozenset) else "set": members}
    if isinstance(v, (list, tuple)):
        return _yaml_safe_args(v)
    if isinstance(v, dict) and _escaped_mapping(v):
        return {"escaped_str": {_escaped_str(k) if isinstance(k, str) else k:
                                _yaml_safe_value(x) for k, x in v.items()}}
    if isinstance(v, dict):
        return {k: _yaml_safe_value(x) for k, x in v.items()}
    return v


def _restored_value(v):
    """A stored argument value read back: a tagged complex number,
    set or escaped string becomes the value it spells, a mapping under
    the `escaped_str` tag becomes the mapping with its keys decoded,
    and lists and mapping values recurse."""
    if isinstance(v, dict) and len(v) == 1:
        (tag, inner), = v.items()
        if tag == "complex" and isinstance(inner, str):
            return complex(inner)
        if tag == "escaped_str" and isinstance(inner, str):
            text = _unescaped_str(inner)
            if text is not None:
                return text
        if tag == "escaped_str" and isinstance(inner, dict):
            keys = [_decoded_escapes(k) if isinstance(k, str) else k
                    for k in inner]
            if None not in keys:
                return {k: _restored_value(x)
                        for k, x in zip(keys, inner.values())}
        if tag in ("set", "frozenset") and isinstance(inner, list):
            members = [_restored_value(m) for m in inner]
            try:
                return set(members) if tag == "set" else frozenset(members)
            except TypeError:
                return v
    if isinstance(v, list):
        return [_restored_value(x) for x in v]
    if isinstance(v, dict):
        return {k: _restored_value(x) for k, x in v.items()}
    return v


_MAX_CORNERS = 64


def _box_corner_arrays(bound) -> list:
    """Intent:
        For a vector or matrix of fixed size whose elements lie in one
        closed finite interval (`[-0.1, 0.1]^13`, `[-1, 1]^(4,4)`), the
        array with every element at the lower end and the one with
        every element at the upper end, as nested lists; [] for any
        other bound. A linear quantity of the elements, such as their
        sum, is least and greatest at these two arrays.
    """
    import dataclasses

    from .domain import Domain, domain_contains
    if not isinstance(bound, Domain) or not bound.dims:
        return []
    try:
        sizes = [int(d) for d in bound.dims]
    except (TypeError, ValueError):
        return []
    if len(bound.pieces) != 1 or any(n < 1 for n in sizes):
        return []
    piece = bound.pieces[0]
    if not (isinstance(piece, tuple) and len(piece) == 2) \
            or getattr(piece, "bare", False):
        return []
    lo, hi = piece
    try:
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return []
    except TypeError:
        return []
    element = dataclasses.replace(bound, dims=())
    ends = [v for v, closed in ((lo, getattr(piece, "closed_lo", True)),
                                (hi, getattr(piece, "closed_hi", True)))
            if closed and domain_contains(v, element)]

    def filled(value, axes):
        if len(axes) == 1:
            return [value] * axes[0]
        return [filled(value, axes[1:]) for _ in range(axes[0])]
    return [filled(v, sizes) for v in dict.fromkeys(ends)]


def _domain_corners(kinds: dict, domain: dict, literal_args: dict) -> list:
    """Intent:
        The corners of a claim's bounded domain box as argument lists,
        in `kinds` order: every combination of each parameter's included
        endpoints, with a literal argument held at its literal, and a
        fixed-size vector or matrix (a sequence parameter, or a number
        parameter bound to a space) at its all-lower and all-upper
        arrays (`_box_corner_arrays`). Empty unless every parameter is a
        real or integer scalar with a finite interval domain, such a
        vector or matrix, or fixed by a literal, and when the box has
        more than `_MAX_CORNERS` corners.

    Notes:
        Only an endpoint the domain includes is used; an open end is not
        in the domain, so a point there is never tried. A value the
        domain excludes is dropped. A raise that needs two parameters at
        their extremes together is invisible to per-parameter sampling
        and found here.
    """
    import itertools

    from .domain import Domain, domain_contains

    choices = []
    for p, k in kinds.items():
        if p in literal_args:
            choices.append([literal_args[p]])
            continue
        bound = domain.get(p)
        if k in SEQUENCE_KINDS or (k in ("scalar", "int")
                                   and getattr(bound, "dims", ())):
            # a space binding makes a parameter annotated as a number a
            # vector or a matrix
            filled = _box_corner_arrays(bound)
            if not filled:
                return []
            choices.append(filled)
            continue
        if k not in ("scalar", "int"):
            return []
        pieces = (bound.pieces if isinstance(bound, Domain) else (bound,))
        ends: list = []
        for piece in pieces:
            if not (isinstance(piece, tuple) and not isinstance(piece, frozenset)
                    and len(piece) == 2):
                return []
            lo, hi = piece
            try:
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    return []
            except TypeError:
                return []
            if getattr(piece, "bare", False):
                # an undeclared direction has no corner: its reach is
                # visited by the sampler's far draws
                return []
            # a float end lies inside the interval as written
            from ._sampling import _inside_as_written
            moved_lo, moved_hi = _inside_as_written(
                lo, hi, getattr(piece, "exact_lo", None),
                getattr(piece, "exact_hi", None))
            lo = lo if getattr(piece, "reach_lo", False) else moved_lo
            hi = hi if getattr(piece, "reach_hi", False) else moved_hi
            if getattr(piece, "closed_lo", True):
                ends.append(lo)
            if getattr(piece, "closed_hi", True):
                ends.append(hi)
        ends = [v for v in dict.fromkeys(ends) if domain_contains(v, bound)]
        if k == "int":
            ends = [int(v) for v in ends if float(v).is_integer()]
        if not ends:
            return []
        choices.append(ends)
    total = 1
    for c in choices:
        total *= len(c)
    if not choices or total > _MAX_CORNERS:
        return []
    return [list(combo) for combo in itertools.product(*choices)]


def _representative_values(kind: str, bound) -> list:
    """Intent:
        A few in-domain values for one scalar parameter: the midpoint
        and the included finite endpoints of each piece of its bound,
        or 0, 1 and -1 when it is unbounded. An integer parameter keeps
        only integer values. Empty for a bound shape with no interval
        pieces.
    """
    from .domain import Domain, domain_contains

    if bound is None or isinstance(bound, str):
        raw = [0.0, 1.0, -1.0]
    else:
        pieces = bound.pieces if isinstance(bound, Domain) else (bound,)
        raw = []
        for piece in pieces:
            if not (isinstance(piece, tuple) and len(piece) == 2):
                continue
            lo, hi = piece
            try:
                finite_lo, finite_hi = math.isfinite(lo), math.isfinite(hi)
            except TypeError:
                continue
            if finite_lo and finite_hi:
                raw.append((lo + hi) / 2)
            if finite_lo and getattr(piece, "closed_lo", True):
                raw.append(lo)
            if finite_hi and getattr(piece, "closed_hi", True):
                raw.append(hi)
            if not (finite_lo or finite_hi):
                raw.extend([0.0, 1.0, -1.0])
    if kind == "int":
        raw = [int(round(v)) for v in raw]
    return [v for v in dict.fromkeys(raw)
            if bound is None or domain_contains(v, bound)]


def _guard_points(fn, facts, kinds: dict, domain: dict,
                  literal_args: dict) -> list:
    """Intent:
        Argument lists, in `kinds` order, that sit on the switching
        surfaces of the function's own guards inside the claim's
        domain: `if x * y == 0.0:` over `x in [-1, 2]` yields points
        with `x = 0`. A coordinate the surface does not fix takes its
        parameter's midpoint (or first representative value), a literal
        argument its literal. Empty unless every parameter is a real or
        integer scalar (or fixed by a literal).

    Notes:
        An equality guard holds on a set of measure zero, which random
        sampling never lands on, so these points are pinned the way the
        domain's corners are. Wall-clock capped at the fast budget; a
        cap that fires yields no points.
    """
    from . import _timeout as _timeout_mod
    from ._timeout import _with_timeout
    from .domain import domain_contains
    from .symbolic._guard_points import guard_surfaces, surface_points

    if facts.tree is None or not (
            facts.branch_count
            or any(isinstance(n, ast.IfExp) for n in ast.walk(facts.tree))):
        return []
    candidates: dict = {}
    for p, k in kinds.items():
        if p in literal_args:
            continue
        if k not in ("scalar", "int"):
            return []
        values = _representative_values(k, domain.get(p))
        if not values:
            return []
        candidates[p] = values

    def compute():
        surfaces, symbols = guard_surfaces(fn, facts)
        if not surfaces:
            return []
        fixed = {symbols[p]: v for p, v in literal_args.items()
                 if p in symbols and isinstance(v, (int, float))
                 and not isinstance(v, bool)}
        if fixed:
            surfaces = [sf.subs(fixed) for sf in surfaces]
        return surface_points(surfaces, symbols, candidates)

    try:
        points = _with_timeout(compute, _timeout_mod.FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return []
    out: list = []
    for point in points:
        args = []
        for p, k in kinds.items():
            if p in literal_args:
                args.append(literal_args[p])
                continue
            v = point.get(p, candidates[p][0])
            if k == "int":
                if not float(v).is_integer():
                    break
                v = int(v)
            bound = domain.get(p)
            if bound is not None and not domain_contains(v, bound):
                break
            args.append(v)
        else:
            if args not in out:
                out.append(args)
    return out


def _lists_value(bound, value) -> bool:
    """Whether a finite set of `bound` names `value`, and the bound does
    not take it out."""
    from .domain import _as_domain
    try:
        dom = _as_domain(tuple(bound) if isinstance(bound, list) else bound)
    except Exception:
        return False
    return value not in dom.excluded and any(
        isinstance(piece, frozenset) and value in piece for piece in dom.pieces)


def _sample_in_domain(value, bound) -> bool:
    """Intent:
        Whether one sampled value lies inside its parameter's declared
        bound, for the probe route's per-trial check. A language domain
        judges every value; otherwise only a real number is judged
        here: a sequence, mapping, string or complex value has its own
        sampler, and a missing value is the missing-value policy's to
        decide. A whole float counts as the integer it
        equals, and an infinity is inside exactly when the bound is
        unbounded in its direction.
    """
    from .domain import domain_contains
    if bound is None:
        return True
    if getattr(bound, "base_type", None) == "L":
        # a language domain judges its own members, strings and
        # structured values included
        try:
            return bool(domain_contains(value, bound))
        except Exception:
            return True
    if isinstance(value, bool) \
            or not isinstance(value, (int, float)) or value != value:
        return True
    try:
        if math.isinf(value) and _lists_value(bound, value):
            # an infinity a finite set names is a point of the domain
            return True
        if math.isinf(value):
            far = math.copysign(sys.float_info.max, value)
            return bool(domain_contains(far, bound)
                        or domain_contains(int(far), bound))
        if domain_contains(value, bound):
            return True
        return (isinstance(value, float) and value.is_integer()
                and bool(domain_contains(int(value), bound)))
    except Exception:
        return True


def _pinned_arg_sets(cj, arity: int, kinds: "list | None" = None) -> list:
    """Intent:
        The claim's recorded counterexamples (`Conjecture.pins`) as
        replayable argument tuples, restored from their YAML-safe
        spellings; entries with the wrong arity are skipped rather
        than misapplied.

    Notes:
        A complex witness is stored tagged, `{"complex": "1+2j"}`, and a
        set as `{"set": [...]}` or `{"frozenset": [...]}`. An
        older record stored a complex witness as a bare string, which is read as a
        complex number only where the parameter's kind can hold one:
        a string parameter's `"j"` stays the string it was.
    """
    out = []
    for pin in cj.pins or []:
        stored = pin.get("args") if isinstance(pin, dict) else None
        if not isinstance(stored, list) or len(stored) != arity:
            continue
        restored = []
        for i, v in enumerate(stored):
            kind = kinds[i] if kinds is not None and i < len(kinds) else None
            if isinstance(v, (dict, list)):
                restored.append(_restored_value(v))
                continue
            if (isinstance(v, str) and ("j" in v or "J" in v)
                    and kind not in ("string", "dict", "bool", "table")
                    and kind not in SEQUENCE_KINDS):
                try:
                    restored.append(complex(v))
                    continue
                except ValueError:
                    pass
            restored.append(v)
        out.append(restored)
    return out


def _claim_family(cj, fn, facts):
    """The registered ClaimFamily for the claim's own base name (the
    part before "[param]"), or None, the same lookup-by-name-then-
    confirm pattern _prove.py's own shape-based dispatch already uses,
    just keyed by claim name instead of function shape. A safety
    predicate additionally dispatches by its relation (the structured
    field the grammar parsed) when the display name doesn't match,
    a renamed predicate claim still reaches its family.

    A family is never offered a claim that binds, by `let` or `funcs=`,
    the family's own name or a name it supplies
    (`_binds_family_name`): what the claim binds means what the claim
    binds it to, whatever the claim is named."""
    base = families.claim_base_name(cj.name)
    family = families.families().get(base)
    if family is not None and not _binds_family_name(cj, base, family) \
            and families._handles(family, fn, facts, cj.name) \
            and _statement_is_family_claim(cj, base, family, facts):
        return family
    if cj.relation in routes.examine_predicates():
        family = families.families().get(cj.relation)
        if family is not None and not _binds_family_name(cj, cj.relation, family):
            return family
    return None


def _binds_family_name(cj, name: str, family) -> bool:
    """Intent:
        Whether the claim binds, by `let` or `funcs=`, the name `name`
        the family is registered under or a name the family supplies
        (`families.supplied_names`).
    """
    own = _own_bindings(cj)
    return bool(own) and bool(own & ({name} | families.supplied_names(family)))


def _own_bindings(cj) -> set:
    """Intent:
        The names the claim binds itself, by `let` or `funcs=`: every
        name in `cj.funcs` but a called name left to be found in the
        function's scope, which `claim` records as its own name, and one
        found there (`cj.scope_bound`).
    """
    scope = cj.scope_bound or frozenset()
    return {n for n, v in (cj.funcs or {}).items()
            if n not in scope and not (isinstance(v, str) and v == n)}


#: the families whose routes read a claim's name rather than its text,
#: with the statement each adjudicates: derivative order and relation,
#: against zero, in the parameter the name brackets
_DERIVATIVE_FAMILY_FORMS = {
    "monotonic_increasing": (1, ">="),
    "monotonic_decreasing": (1, "<="),
    "affine": (2, "=="),
    "convex": (2, ">="),
    "concave": (2, "<="),
}

_ACCURATE = "mathema.f.accurate"

_COMPARISON_RELATIONS = frozenset({"==", "~=", "!=", "<=", ">=", "<", ">"})

#: the families stated as `f(<params>) == f(<params>)`, the call agreeing
#: with itself, each examining one way it could fail to
_SELF_AGREEMENT_FAMILIES = frozenset({"is_deterministic", "is_reproducible",
                                      "is_state_safe"})

#: the families whose claim states a REGION under the family's name (the
#: restriction form, `{name: is_defined, statement: "x >= 0"}`), each
#: with the stratum its region belongs to (P9): `is_defined` is
#: mathematics (the region where the function has a value, a derive
#: guard and a probe), `is_overflow_safe` is computation (the region
#: where one implementation does not overflow, adjudicated by execution
#: only)
REGION_ROW_STRATA = {"is_defined": "mathematics",
                     "is_overflow_safe": "computation"}


def region_row_kind(name) -> "str | None":
    """The region family a claim name belongs to (`is_defined` for
    `is_defined`, `is_defined[2]` and `is_defined@axis=0`, `is_overflow_safe` for
    `is_overflow_safe` and `is_overflow_safe[x]`), or None for any
    other name."""
    base = families.claim_base_name(name)
    return base if base in REGION_ROW_STRATA else None


def _squash(text) -> str:
    """Claim text with all whitespace removed, for comparing two
    spellings of the same expression."""
    return "".join((text or "").split())


def _statement_is_family_claim(cj, base: str, family, facts) -> bool:
    """Intent:
        Whether the claim's statement is the one the family registered
        under its name adjudicates, so a name alone never swaps the
        question being asked.

    Notes:
        A predicate statement (`is_pole_safe(x)`, `is_symmetric(f(A))`)
        matches the family of the same name. The derivative-sign
        families match `d(f(<params>), p) >= 0` and its siblings, with
        `p` the bracketed parameter and a keyword-only parameter passed
        by keyword. `is_numerically_stable` matches
        `g(f, <params>) == 1` with `g` bound to `mathema.f.accurate`. `is_deterministic`, `is_reproducible` and
        `is_state_safe` match `f(<params>) == f(<params>)`, a keyword-only
        parameter passed by keyword (`analysis.call_text`). `is_defined` states a region under its name (the
        restriction form in docs/conditional-claims.md) and so accepts
        any comparison. A family that dispatches on the function's
        shape and reads the claim's own text (the dot-product, sum and
        fold lifters) accepts any statement. A registered family outside
        core's named kinds also takes a statement whose relation is one it
        declares (`families.declared_relations`), such as `in`.
    """
    from .claim_families import (MatrixPropertyFamily, OutputPredicateFamily,
                                 _NamedClaimFamily)
    if cj.relation in routes.examine_predicates() \
            or cj.relation not in _COMPARISON_RELATIONS:
        return cj.relation == base or (
            cj.relation in families.declared_relations(family)
            and not isinstance(family, (_NamedClaimFamily, MatrixPropertyFamily,
                                        OutputPredicateFamily)))
    if region_row_kind(base):
        return True
    if base in _DERIVATIVE_FAMILY_FORMS:
        param = cj.name[len(base):]
        if not (param.startswith("[") and param.endswith("]")):
            return False
        return _states_derivative_form(cj, base, param[1:-1], facts)
    if base in _SELF_AGREEMENT_FAMILIES:
        from .analysis import call_text
        call = call_text(facts)
        return (cj.relation == "==" and _squash(cj.lhs) == _squash(call)
                and _squash(cj.rhs) == _squash(call))
    if base == "is_numerically_stable":
        bound = (cj.funcs or {}).get("g")
        from .f import accurate
        return (cj.relation == "==" and _squash(cj.rhs) == "1"
                and _squash(cj.lhs) == _squash(
                    f"g(f, {', '.join(facts.params)})")
                and (bound == _ACCURATE or bound is accurate))
    return not isinstance(family, (_NamedClaimFamily, MatrixPropertyFamily,
                                   OutputPredicateFamily))


def _states_derivative_form(cj, base: str, param: str, facts) -> bool:
    """Intent:
        Whether the claim states the derivative-sign fact the family
        `base` adjudicates in `param`: `d(f(<params>), param) >= 0` for
        `monotonic_increasing`, `d(f(<params>), param, param) == 0` for
        `affine`, and the rest of `_DERIVATIVE_FAMILY_FORMS`, with the
        call naming every parameter of f in order, a keyword-only one by
        keyword (`analysis.call_text`).
    """
    from .analysis import call_text
    order, relation = _DERIVATIVE_FAMILY_FORMS[base]
    call = call_text(facts)
    expected = f"d({call}, {', '.join([param] * order)})"
    return (cj.relation == relation and _squash(cj.rhs) == "0"
            and _squash(cj.lhs) == _squash(expected))


def _derivative_family_by_statement(cj, fn, facts) -> "tuple | None":
    """Intent:
        The derivative-sign family whose statement the claim writes, for
        a claim under any name: `(family, family_claim_name)`, e.g. the
        `monotonic_increasing` family and `monotonic_increasing[x]` for
        `d(f(x), x) >= 0`. None when the statement is no family's, when
        the claim binds its own `d` or `f`, carries a tolerance, chains
        comparisons or states a negation, or when the family declines
        the function.
    """
    if cj.links or cj.negated or cj.tolerance is not None \
            or {"d", "f"} & set(cj.funcs or {}):
        return None
    for base in _DERIVATIVE_FAMILY_FORMS:
        for param in facts.params:
            if not _states_derivative_form(cj, base, param, facts):
                continue
            family = families.families().get(base)
            name = f"{base}[{param}]"
            if family is not None and families._handles(family, fn, facts, name):
                return family, name
    return None


def _derivative_family_decides(cj, fn, facts) -> bool:
    """Intent:
        Whether a derivative-sign family's probe decides the claim: the
        claim names that family and states its statement, or states it
        under another name (`_derivative_family_by_statement`), and the
        parameter the derivative is taken in is a real scalar, the only
        kind that family's probe draws.
    """
    named = _claim_family(cj, fn, facts)
    if named is not None and families.claim_base_name(cj.name) in _DERIVATIVE_FAMILY_FORMS:
        name = cj.name
    else:
        found = _derivative_family_by_statement(cj, fn, facts)
        if found is None:
            return False
        name = found[1]
    if "[" not in name or not name.endswith("]"):
        return False
    param = name[name.index("[") + 1:-1]
    return facts.param_kinds.get(param) == "scalar"


def _derivative_outside_the_family_forms(cj, facts, *,
                                         unliftable: bool = False) -> "str | None":
    """Intent:
        The reason the probe leaves a derivative claim undecided when it
        is written in none of the derivative-sign families' spellings
        (`d(f(x), x) >= 1`, `d(f(x), x) > 0`, `0 <= d(f(x), x)`): the
        probe evaluates `d` only in those spellings, and this one is not
        among them; when `unliftable` (derive could not lift the body)
        it says so too. None for a claim whose only form the probe lacks
        is not `d`, one binding its own `d`, or one written in a family's
        spelling.
    """
    if routes.unsupported_forms("probe", cj) != ["d"] or "d" in (cj.funcs or {}):
        return None
    if any(_states_derivative_form(cj, base, param, facts)
           for base in _DERIVATIVE_FAMILY_FORMS for param in facts.params):
        return None
    why = ("the probe decides a derivative claim only as the shape claims "
           "state it (a first derivative compared with 0 by <= or >=, a "
           "second derivative compared with 0 by ==, <= or >=), and "
           f"{cj.lhs} {cj.relation} {cj.rhs} is not one of them")
    if unliftable:
        why += ", while derive could not read the body"
    return why


def _how_the_family_checks(family_name: str) -> str:
    """Intent:
        The sentence a claim decided by a derivative-sign family's probe
        carries: which family check decided it and how that check reads
        the derivative (`as convex[x] does, with the second derivative
        estimated by finite differences`).
    """
    base = families.claim_base_name(family_name)
    order, _ = _DERIVATIVE_FAMILY_FORMS[base]
    param = family_name[len(base) + 1:-1]
    how = (f"comparing f at ordered pairs of {param}" if order == 1 else
           "with the second derivative estimated by finite differences")
    return f"the probe decided it as {family_name} does, {how}"


def _lengths_scope(cj, family, facts):
    """Intent:
        The context a derive attempt runs in: a family claim that asks
        whether calls agree with each other (`is_deterministic`,
        `is_reproducible`, `is_state_safe`) or how accurate they are
        (`is_numerically_stable`) is not judged at the sequence lengths
        where the call raises, which say nothing about agreement or
        accuracy; every other claim is.
    """
    import contextlib

    from .symbolic._prove import lengths_unjudged
    base = families.claim_base_name(cj.name)
    try:
        agreement = (base in _SELF_AGREEMENT_FAMILIES
                     or base == "is_numerically_stable") \
            and _statement_is_family_claim(cj, base, family, facts)
    except Exception:
        agreement = False
    return lengths_unjudged() if agreement else contextlib.nullcontext()


def _resolve_func_ref(ref: str, *, root: str = "."):
    """A dotted `module.qualname` string (a mathema-internal helper, or
    any other importable function, the same shape a spec key already
    uses) resolved to the live callable it names, including a method
    key like `pkg.mod.Class.method` (the longest importable prefix is
    the module, the rest is walked as attributes). A language-tagged
    key (`<tag>:src/ema#ema`) resolves through its registered target
    resolver instead, so a store sweep reaches foreign implementations
    the same way it reaches Python ones. `None` if nothing importable
    or the name isn't found there. A method or attribute of a runtime
    type's class (`pandas.Series.std`, `numpy.ndarray.T`) resolves to
    its receiver form, a function of the receiver `a`
    (`runtime_types._receivers.receiver_form`)."""
    from .targets import _prefix_walk

    if ":" in ref:
        from ._target_resolvers import get_resolver
        resolver = get_resolver(ref.partition(":")[0])
        if resolver is not None:
            try:
                resolved = resolver(ref, root)
            except Exception:
                return None
            if resolved is not None:
                return resolved.functions.get(ref)
        return None
    if "." not in ref:
        return None
    from .runtime_types._receivers import receiver_form
    receiver = receiver_form(ref)
    if receiver is not None:
        return receiver
    walked = _prefix_walk(ref, root)
    if walked is None:
        return None
    obj = walked[2]
    return obj if callable(obj) else None

# what parameter kind (analysis.py's _param_kinds vocabulary) a stated
# domain base type corresponds to, for reconciling a let-declared type
# against the real parameter's own annotation.
_BASE_TYPE_KIND = {"Z": "int", "N": "int", "R": "scalar", "C": "complex"}


# which real parameter kinds (analysis.param_kinds' vocabulary) a
# language's member kind is compatible with: a row is a mapping the body
# reads as a dict, a table is a table parameter or one iterated or
# subscripted, an object is anything the body does not pin down; a
# sequence is any of the runtime types' sequence kinds (a list, a
# vector, a matrix)
_KIND_COMPATIBLE = {
    "string": {"string"},
    "mapping": {"dict"},
    "sequence": set(SEQUENCE_KINDS),
    "object": {"dict", "unknown"} | SEQUENCE_KINDS,
    "row": {"dict"},
    "table": {"table", "dict"} | SEQUENCE_KINDS,
}


def _kind_compatible(stated: str, real: "str | None") -> bool:
    """Intent:
        Whether a real parameter of kind `real` can take members of
        a domain whose stated kind is `stated`. An unknown real kind
        is compatible with anything; otherwise the table above, and
        equality for a kind outside it.
    """
    if real in (None, "unknown"):
        return True
    return real in _KIND_COMPATIBLE.get(stated, {stated})


def _stated_kind(bound) -> str:
    """Intent:
        The parameter kind a stated domain type corresponds to: the
        table above for a number set, and for a language domain the
        kind of the language itself (a string language is `"string"`,
        a schema language `"mapping"` or `"object"`), read from the
        resolved language and falling back to `"string"` when it does
        not resolve (validation reports that separately).
    """
    base_type = getattr(bound, "base_type", None)
    if base_type == "L":
        from .domain import LanguageRef
        for piece in getattr(bound, "pieces", ()):
            if isinstance(piece, LanguageRef):
                return language_kind(piece)
        return "string"
    return _BASE_TYPE_KIND.get(base_type, str(base_type).lower())


def language_kind(piece) -> str:
    """Intent:
        The kind of the members of the language a `LanguageRef` names
        (`"string"`, `"mapping"`, `"row"`, `"sequence"`, `"object"`,
        `"table"`), read from the resolved language, and `"string"` when
        it does not resolve.
    """
    from .languages import resolve_language
    try:
        return resolve_language(piece).kind
    except Exception:
        return "string"


def _language_field_bounds(cj_domain: dict) -> dict:
    """Intent:
        `{param: {field: bound}}` for every parameter bound to a
        single schema language, from the one-deep field domains its
        `fields()` states: a numeric field keeps its bound (an
        `Interval`, one side open or both, a named number set, a
        numeric `Domain`), a text field stated as a language keeps that
        `LanguageRef`, and a field with no reading (a categorical,
        None) is present with the bound None. A union of languages or
        a language without fields leaves the parameter out.
    """
    from .domain import LanguageRef
    from .languages import resolve_language
    out: dict = {}
    for p, b in cj_domain.items():
        if getattr(b, "base_type", None) != "L":
            continue
        refs = [piece for piece in b.pieces if isinstance(piece, LanguageRef)]
        if len(refs) != 1 or len(b.pieces) != 1:
            continue
        try:
            fields = resolve_language(refs[0]).fields()
        except Exception:
            continue
        if fields:
            out[p] = dict(fields)
    return out


def _is_numeric_bound(bound) -> bool:
    from .domain import Domain
    if isinstance(bound, Domain):
        return bound.base_type in ("R", "Z", "N")
    return bound in ("Z", "N", "R") or isinstance(bound, tuple)


def _length_domain(bound):
    """Intent:
        The domain of `len(p.field)` for a text field: its language's
        length bound as a whole-number interval, or N.
    """
    from .domain import Domain, Interval, LanguageRef
    length = bound.refinement("len") if isinstance(bound, LanguageRef) else None
    if length is None:
        return "N"
    from .domain import refinement_range
    lo, hi = refinement_range(length)
    return Domain(base_type="N" if hi is None else "Z",
                  pieces=() if hi is None else (Interval(float(lo), float(hi)),),
                  explicit_type=True)


def _path_bound(p: str, path: str, fields: dict, cj_domain: dict):
    """Intent:
        The bound of the field `path` reads off parameter `p`: the
        claim's own binding of that path, or of the same path with every
        index read as `[*]`, else the language's, found by walking its
        `fields()`: a nested mapping for a record, and the elements of
        a list field under `"[*]"`, as a one-item list, as the element
        record stated under the field's own name, or under the field's
        starred name (`lines[*]`). None when neither states one.
    """
    import re as _re
    from .domain import path_steps
    for key in (f"{p}.{path}", _re.sub(r"\[\d+\]", "[*]", f"{p}.{path}")):
        if key in cj_domain:
            return cj_domain[key]
    steps = path_steps(f".{path}")
    node = fields
    i = 0
    while i < len(steps):
        step = steps[i]
        indexed = isinstance(step, int) or step == "*"
        if isinstance(node, list):
            # a list field stated as a one-item list of its element (a
            # tuple is a bound, an interval's two ends)
            if len(node) != 1:
                return None
            node = node[0]
            if indexed:
                i += 1
            continue
        if not isinstance(node, dict):
            return None
        if indexed:
            # the elements of a list field: under `"[*]"`, or the
            # mapping is the element record itself
            node = node.get("[*]", node)
            i += 1
            continue
        if step in node:
            node = node[step]
        elif f"{step}[*]" in node and i + 1 < len(steps) and (
                isinstance(steps[i + 1], int) or steps[i + 1] == "*"):
            # the elements stated under the field's starred name
            node = node[f"{step}[*]"]
            i += 1
        else:
            return None
        i += 1
    return None if isinstance(node, (dict, list)) else node


def _categorical_levels(bound) -> "frozenset | None":
    """Intent:
        The levels of a categorical field: its bound as a finite set of
        strings (a set, or a domain whose one piece is that set and
        which admits no missing value), else None.
    """
    from .domain import Domain
    if isinstance(bound, Domain):
        if bound.dims or bound.excluded or len(bound.pieces) != 1 \
                or not isinstance(bound.pieces[0], frozenset) \
                or getattr(bound, "absent", False) or getattr(bound, "members", ()):
            return None
        bound = bound.pieces[0]
    if isinstance(bound, frozenset) and bound \
            and all(isinstance(v, str) for v in bound):
        return bound
    return None


def _row_lift_domain(fn, facts, cj_domain: dict) -> "tuple[dict | None, str]":
    """Intent:
        `(field_domain, reason)`: the `p.field` and `p.field.len`
        bounds the lift binds for every language-bound parameter, from
        the fields the body reads, or `(None, reason)` naming the first
        parameter or field with no symbolic reading: a parameter whose
        language states no fields, or a field read as a value that is
        not a number (text read as text, a categorical whose levels
        neither the claim nor the language states). A categorical field
        whose levels are stated (`_categorical_levels`) is bound to that
        set of strings, for the derive route to split on.
    """
    from .domain import LanguageRef
    from .symbolic._base import field_reads
    schema = _language_field_bounds(cj_domain)
    out: dict = {}
    for p, b in cj_domain.items():
        if getattr(b, "base_type", None) != "L":
            continue
        if p not in schema or facts.tree is None:
            return None, (f"{p} is quantified over a language with no "
                          "field reading")
        plain, length_only = field_reads(facts.tree, p)
        if not (plain or length_only):
            return None, (f"derive cannot read the function, which reads "
                          f"no field of {p}, so the claim is decided by "
                          "running the code")
        for f in plain:
            bound = _path_bound(p, f, schema[p], cj_domain)
            levels = _categorical_levels(bound)
            if levels is not None:
                out[f"{p}.{f}"] = levels
                continue
            if not _is_numeric_bound(bound):
                return None, (f"derive cannot read the function's field "
                              f"{p}.{f}, which is not a number, so the "
                              "claim is decided by running the code")
            out[f"{p}.{f}"] = bound
        for f in length_only:
            bound = _path_bound(p, f, schema[p], cj_domain)
            if not isinstance(bound, LanguageRef):
                return None, (f"the body reads len({p}.{f}), and {p}.{f} "
                              "is not a text field")
            out[f"{p}.{f}.len"] = _length_domain(bound)
    return out, ""


#: the most cases a split on categorical fields' levels proves one by one
_MAX_LEVEL_CASES = 16


def _level_split_proof(levels: dict, prove_case):
    """Intent:
        A proof by cases over categorical fields: `levels` maps each
        field to its finite set of levels, and `prove_case(case)` proves
        the claim with each field bound to one level. Proven when every
        combination is proven by the same mechanism (equal meta), the
        sketch naming each case; otherwise undecided, naming the first
        case that is not proven, or the count past `_MAX_LEVEL_CASES`.
    """
    import itertools

    from .symbolic._proof_support import ProofResult
    keys = sorted(levels)
    combos = list(itertools.product(*(sorted(levels[k]) for k in keys)))
    split = " and ".join(keys)
    if len(combos) > _MAX_LEVEL_CASES:
        return ProofResult(
            "undecided",
            sketch=f"derive would split on {split} into {len(combos)} cases, "
                   f"more than the {_MAX_LEVEL_CASES} it proves one by one")
    proved = []
    for combo in combos:
        case = {k: frozenset({v}) for k, v in zip(keys, combo)}
        named = ", ".join(f"{k} = {v!r}" for k, v in zip(keys, combo))
        result = prove_case(case)
        if result.status != "proven":
            return ProofResult(
                "undecided",
                sketch=f"split on {split}: the case {named} is not proven "
                       f"({result.status}: {result.sketch})")
        proved.append((named, result))
    first_meta = dict(proved[0][1].meta or {})
    if any(dict(r.meta or {}) != first_meta for _n, r in proved[1:]):
        return ProofResult(
            "undecided",
            sketch=f"split on {split}: every case is proven, by different "
                   f"mechanisms, so no one route states the proof")
    quantifiers = {r.quantifier for _n, r in proved}
    return ProofResult(
        "proven",
        sketch=f"split on {split} over its levels: "
               + "; ".join(f"{n}: {r.sketch}" for n, r in proved),
        quantifier=quantifiers.pop() if len(quantifiers) == 1 else None,
        meta=first_meta)


def _ref_resolves(ref, resolve) -> bool:
    try:
        resolve(ref)
    except Exception:
        return False
    return True


def _adaptor_inferred_domains(fn, facts, cj_domain: dict) -> dict:
    """Intent:
        `{param: (language domain, adaptor name, annotation text)}` for
        every parameter no binding names whose annotation a registered
        language adaptor turns into a language. The domain names the
        language by its own name when that resolves, else by the
        annotation's dotted path when the annotation is a class the
        adaptors accept again; an annotation whose language can be
        named neither way infers nothing, since a record must be able
        to resolve what it states.
    """
    if fn is None:
        return {}
    from ._annotation_text import annotation_text
    from .domain import Domain, LanguageRef, language_ref
    from .languages import adapt_annotation, resolve, resolves
    from .types import _hints, _optional_parts
    hints = _hints(fn)
    out: dict = {}
    for p in facts.params:
        hint = hints.get(p)
        if p in cj_domain or hint is None:
            continue
        # the adaptor reads the type without its None; the absence an
        # Optional annotation admits is added to the language domain
        optional, inner = _optional_parts(hint)
        found = adapt_annotation(inner)
        if found is None:
            continue
        language, adaptor = found
        named = language_ref(language.name)
        if named is not None and _ref_resolves(named, resolve):
            ref = named
        elif isinstance(inner, type) and resolves(
                f"{inner.__module__}.{inner.__qualname__}"):
            ref = LanguageRef(f"{inner.__module__}.{inner.__qualname__}")
        else:
            continue
        out[p] = (Domain(base_type="L", pieces=(ref,), explicit_type=True,
                         absent=optional),
                  adaptor, annotation_text(hint))
    return out


def parameter_domain_facts(fn, facts) -> dict:
    """Intent:
        The domain each parameter's own annotation, default or guard
        states, `{param: (bound, category, detail)}`, the one reading
        every route and the clarity score start from. An `int`
        annotation gives the integers (`int`); a `Literal`, an `Enum`
        or a `bool` its stated values (`stated_values`); an unannotated
        parameter defaulting to a bool the two flags (`flag`, the
        default as detail); a guard refusing every value outside a set
        of strings that set, the working domain it leaves (`guard`); a
        registered language adaptor its language (`adaptor`, detail
        `(adaptor name, annotation text)`); a `str` annotation the type
        of strings (`text`, the annotation text as detail). An
        `Optional` annotation adds the absence of the object to a
        language or text domain. A parameter nothing states is left
        out.
    """
    from ._annotation_text import annotation_text
    from .domain import Domain
    from .hazards import finite_guard_sets
    from .types import _hints, missing_policy_from_signature
    if facts is None:
        return {}
    out: dict = {}
    kinds = facts.param_kinds or {}
    for p in facts.params:
        if kinds.get(p) == "int":
            out[p] = ("Z", "int", None)
    for p, vals in (getattr(facts, "finite_domains", {}) or {}).items():
        out.setdefault(p, (frozenset(vals), "stated_values", None))
    try:
        signature = inspect.signature(fn).parameters if fn is not None else {}
    except (TypeError, ValueError):
        signature = {}
    for p in facts.params:
        param = signature.get(p)
        if (param is not None and p not in out
                and param.annotation is inspect.Parameter.empty
                and isinstance(param.default, bool)):
            out[p] = (frozenset({False, True}), "flag", param.default)
    for p, values in finite_guard_sets(facts).items():
        if p not in out:
            out[p] = (values, "guard", None)
    try:
        adapted = _adaptor_inferred_domains(fn, facts, out)
    except Exception:
        adapted = {}
    for p, (bound, adaptor, hint_text) in adapted.items():
        out[p] = (bound, "adaptor", (adaptor, hint_text))
    hints = _hints(fn) if fn is not None else {}
    policy = missing_policy_from_signature(fn) if fn is not None else {}
    for p in facts.params:
        if p in out or kinds.get(p) != "string" or p not in hints:
            continue
        defaults = policy.get(p)
        optional = bool(defaults is not None and defaults.annotated and defaults.absent)
        out[p] = (Domain(base_type="S", explicit_type=True, absent=optional,
                         clause=True),
                  "text", annotation_text(hints[p]))
    return out


def parameter_domains(fn, facts=None) -> dict:
    """Intent:
        `{param: bound}` for every parameter whose annotation, default
        or guard states its domain (`parameter_domain_facts`), or that
        an `enforce_domain()` guard holds to a domain (which takes the
        place of what the annotation states, as it does for the
        checks), each completed from the annotation's missing-value
        defaults (`domain.complete`) exactly as a claim's resolved
        domain is: the completed domain the checks use and the clarity
        score reads.
    """
    from .domain import NO_ANNOTATION, complete
    from .types import missing_policy_from_signature
    if facts is None:
        try:
            facts = effective_facts(fn)
        except Exception:
            return {}
    policy = missing_policy_from_signature(fn)
    stated = {p: bound for p, (bound, _category, _detail)
              in parameter_domain_facts(fn, facts).items()}
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    stated.update({p: bound for p, bound in enforced.items()
                   if p in facts.params})
    out: dict = {}
    for p, bound in stated.items():
        try:
            out[p] = complete(bound, policy.get(p, NO_ANNOTATION))
        except Exception:
            out[p] = bound
    return out


def _language_meta(bounds: dict) -> dict:
    """Intent:
        The record's statement of every language a claim was
        adjudicated over: per parameter, one description per language
        piece (name, source, level, kind, persisted form), so a reader
        of the record sees what `L[ascii]` resolved to. A language that
        does not resolve is left out; validation has already reported
        it.
    """
    from .domain import LanguageRef
    from .languages import describe_language
    out: dict = {}
    for p, b in sorted(bounds.items()):
        if getattr(b, "base_type", None) != "L":
            continue
        described = []
        for piece in b.pieces:
            if isinstance(piece, LanguageRef):
                try:
                    described.append(describe_language(piece))
                except Exception:
                    continue
        if described:
            out[p] = described
    return out

GRAMMAR = "mathema"

# the closeness default: what an equality (or slack on an inequality)
# claim uses when it states no tolerance of its own. A claim narrows or
# widens it per claim (a `tolerance:` field, or an explicit epsilon
# written into the law); the verified record states this default once,
# record-level, so the resolved value is always visible.
DEFAULT_TOLERANCE = 1e-9    # this module's own statement dialect (record-schema.md's
                       # `grammar` field), see mathema.data.grammar.GRAMMAR for
                       # the one other grammar in the codebase today.

def _declared_rel_tol(cj) -> float:
    """Intent:
        The relative allowance an equality gets on the probe route: none
        when the claim declared its tolerance, which is then the whole
        allowance, and the default relative tolerance otherwise.
    """
    from .probing import DEFAULT_RELATIVE_TOLERANCE
    return 0.0 if cj.tolerance is not None else DEFAULT_RELATIVE_TOLERANCE


def _runtime_dim(value, axis=0):
    """`dim(value, axis)` at evaluation time: the size of the axis-th
    dimension of a nested-sequence value, descending first elements;
    `dim(value)` is the first axis. Raises IndexError past the value's
    depth, the same honest failure an over-indexed axis deserves."""
    v = value
    for _ in range(int(axis)):
        v = v[0]
    return len(v)


def _runtime_det(value) -> float:
    """`det(value)` at evaluation time: the determinant of a square
    matrix value (nested lists or an array), through numpy. Raises
    ValueError when numpy is not importable, and numpy's own error for
    a value that is not a square matrix."""
    from .matrices import _numpy
    np = _numpy()
    if np is None:
        raise ValueError("det needs numpy")
    return float(np.linalg.det(np.asarray(value, dtype=float)))


class _NoRealValue(ValueError):
    """A function in the claim's own expression has no real value at the
    argument it was given (`sqrt(-0.5)`, `log(0)`, `gamma(-1)`)."""


def claim_side_has_no_value(exc: BaseException) -> bool:
    """Intent:
        Whether an exception from evaluating the claim's own expression
        (not the function under test) means the claim has no real value
        at that point: one of its functions left its real domain, or it
        divided by zero.
    """
    return isinstance(exc, (_NoRealValue, ZeroDivisionError))


def _real_only(real_fn):
    """A law function whose domain error is raised as `_NoRealValue`."""
    def call(v):
        try:
            return real_fn(v)
        except ValueError as e:
            name = getattr(real_fn, "__name__", "call")
            raise _NoRealValue(f"{name}({v!r}) has no real value") from e
    call.__name__ = getattr(real_fn, "__name__", "call")
    return call


def _linalg_eval_words():
    """The module holding the claim words' exact arithmetic."""
    from . import _linalg_eval
    return _linalg_eval


def _real_or_complex(real_fn, complex_fn, exact_fn=None):
    """A law function that computes a complex argument (a Python or
    numpy complex) with its `cmath` counterpart and anything else with
    its `math` one; a real argument outside the real domain raises
    `_NoRealValue`, and an exact rational beyond float range (the value
    a claim word keeps there) is computed with `exact_fn`, when given."""
    from fractions import Fraction
    real_call = _real_only(real_fn)

    def call(v):
        if isinstance(v, complex):
            return complex_fn(complex(v))
        if exact_fn is not None and isinstance(v, Fraction):
            try:
                return real_call(v)
            except OverflowError:
                return exact_fn(v)
        return real_call(v)
    call.__name__ = getattr(real_fn, "__name__", "call")
    return call


def _type_of(value):
    """The type of one value, as `type(value)` gives it; never the
    three-argument form, which builds a class."""
    return type(value)


_SAFE_FUNCS = {
    "abs": abs, "min": min, "max": max, "len": len, "sum": sum,
    "dim": _runtime_dim, "det": _runtime_det,
    # output-shape builtins for the output-contract invariants
    # (preserves_type, is_permutation_of_input): probe-only, harmless,
    # not sympy functions (the derive route reports them unsupported and
    # the probe evaluates them).
    "sorted": sorted, "type": _type_of,
    # a value's text, for a round trip through a parser that returns an
    # object: probe-only, the derive route has no reading of it
    "str": str,
    # the call a claim's `@` is compiled to (`_exact_products`)
    "_exact_matmul": lambda a, b: _linalg_eval_words().matmul(a, b),
    "_exact_arith": lambda op, a, b: _linalg_eval_words().arith(op, a, b),
    # sympy's own capitalization, mirroring _math_vocab._SYMPY_FUNCS's
    # Abs/Min/Max synonyms so a claim written that way adjudicates on
    # either route
    "Abs": abs, "Min": min, "Max": max,
    # over C (a complex argument) each elementary function is its
    # principal complex value, as the derive route reads it
    "sqrt": _real_or_complex(math.sqrt, _cmath.sqrt,
                             lambda v: _linalg_eval_words().exact_sqrt(v)),
    "exp": _real_or_complex(math.exp, _cmath.exp),
    "log": _real_or_complex(math.log, _cmath.log,
                            lambda v: _linalg_eval_words().exact_log(v)),
    "log10": _real_or_complex(math.log10, _cmath.log10,
                              lambda v: _linalg_eval_words().exact_log(v, 10)),
    "log2": _real_or_complex(math.log2, lambda z: _cmath.log(z, 2),
                             lambda v: _linalg_eval_words().exact_log(v, 2)),
    "sin": _real_or_complex(math.sin, _cmath.sin),
    "cos": _real_or_complex(math.cos, _cmath.cos),
    "tan": _real_or_complex(math.tan, _cmath.tan),
    "norm": abs,   # see symbolic.py's _SYMPY_FUNCS: same placeholder scope
    "floor": math.floor, "ceil": math.ceil,
    # parity with _math_vocab._SYMPY_FUNCS (the derive route's own
    # vocabulary): every name there with a direct `math` module
    # equivalent, so a claim using one of these can be adjudicated on
    # either route, not proven on derive and silently unrecognized on
    # probe. `factorial` evaluates as gamma(x + 1), the continuous
    # extension the derive route already reasons about (sympy.factorial
    # is gamma-based), so both routes compute the same mathematical
    # object; math.gamma's own pole raises at non-positive integers
    # behave like any other raising sample.
    "factorial": _real_only(lambda v: math.gamma(v + 1)),
    "asin": _real_or_complex(math.asin, _cmath.asin),
    "acos": _real_or_complex(math.acos, _cmath.acos),
    "atan": _real_or_complex(math.atan, _cmath.atan),
    "sinh": _real_or_complex(math.sinh, _cmath.sinh),
    "cosh": _real_or_complex(math.cosh, _cmath.cosh),
    "tanh": _real_or_complex(math.tanh, _cmath.tanh),
    "gamma": _real_only(math.gamma), "lgamma": _real_only(math.lgamma),
    "erf": math.erf, "erfc": math.erfc,
    # complex accessors (the derive route's re/im/conjugate/arg): each
    # accepts a plain real too, so a claim using them adjudicates on
    # either route.
    "re": lambda v: v.real if isinstance(v, complex) else float(v),
    "im": lambda v: v.imag if isinstance(v, complex) else 0.0,
    "conjugate": lambda v: v.conjugate() if isinstance(v, complex) else float(v),
    "arg": lambda v: _cmath.phase(complex(v)),
}
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name,
                  ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div,
                  ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd, ast.List, ast.Tuple,
                  ast.Subscript, ast.Index, ast.Slice,
                  # the matrix product, and a keyword argument
                  # (`sum(A, axis=0)`)
                  ast.MatMult, ast.keyword,
                  # truth-valued law expressions (`f(a, b) == (a <= b)`):
                  # comparisons and boolean connectives evaluate to
                  # Python bools, which are ints, so both routes treat
                  # them as the 0/1 quantity they are. Membership and
                  # identity operators stay out: `in` belongs to the
                  # quantifier grammar, `is` proves nothing about values
                  ast.Compare, ast.BoolOp, ast.And, ast.Or, ast.Not,
                  ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
                  # a dict literal, for a dict-returning function's own
                  # output claim (`f(x) == {"a": x}`); the probe
                  # evaluates it and _close compares dicts, the derive
                  # route declines and falls back.
                  ast.Dict)

# _EXC_TYPES (the exception names a raises(...) claim may assert) lives
# in records.py, imported above; consumers that used to find it here
# still can.


def _resolve_exception_type(name: str, fn) -> "type | None":
    """Intent:
        The exception class a `raises(f(x), <name>)` claim names, or
        None when nothing resolves it. Tried in order: the fixed
        `_EXC_TYPES` table, a built-in exception, a dotted path
        (`numpy.linalg.LinAlgError`: the longest importable module
        prefix, then attributes), and a bare name on the target's own
        module or one of its parent packages (`LinAlgError` for a
        `numpy.linalg` function, `StatisticsError` for
        `statistics.mean`).
    """
    import builtins
    import importlib

    def _exception_class(obj) -> bool:
        return isinstance(obj, type) and issubclass(obj, BaseException)

    if name in _EXC_TYPES:
        return _EXC_TYPES[name]
    if _exception_class(getattr(builtins, name, None)):
        return getattr(builtins, name)

    def _walk(module_name: str, attrs: list):
        try:
            obj = importlib.import_module(module_name)
        except Exception:
            return None
        for attr in attrs:
            obj = getattr(obj, attr, None)
            if obj is None:
                return None
        return obj if _exception_class(obj) else None

    parts = name.split(".")
    if len(parts) > 1:
        from ._claim_reach import path_refusal
        if path_refusal(name) is not None:
            return None
        for cut in range(len(parts) - 1, 0, -1):
            found = _walk(".".join(parts[:cut]), parts[cut:])
            if found is not None:
                return found
        return None
    module = getattr(fn, "__module__", None) or ""
    if not module and getattr(fn, "__self__", None) is not None:
        module = type(fn.__self__).__module__
    pieces = module.split(".") if module else []
    for cut in range(len(pieces), 0, -1):
        found = _walk(".".join(pieces[:cut]), [name])
        if found is not None:
            return found
    return None


@dataclass
class Conjecture:
    """One parsed claim, ready to be adjudicated: a relation between
    `lhs` and `rhs` over the function under test (`f`), the evidence
    route it's checked on, and everything a proof/probe attempt needs
    (declared domain, tolerance, prior counterexamples to replay, extra
    functions a multi-function law refers to). Built by `claim()`, which
    parses a claim's law text into these fields."""
    name: str
    lhs: str
    rhs: str
    relation: str = "=="        # "==" | "<=" | ">=" | ... | "in" | "not in"
    rhs_bound: object = None    # the domain a membership relation's rhs names, else None
    source: str = "user"
    route: str = "best"         # "best" (default cascade) | "probe" | "derive" | "examine" (see claim-driven-
                                 # development/0.1.0/claim-anatomy.md). "best" is
                                 # input-only: the cascade derive -> derive:extensive
                                 # -> probe, with the output record naming whichever
                                 # mechanism actually settled it ("auto" is retired,
                                 # an unknown route now, skipped loudly).
                                 # "derive:math_only" adjudicates as "derive" and
                                 # spawns no `[float]` companion.
    grammar: str = GRAMMAR      # statement dialect (record-schema.md's `grammar` field).
                                 # this module implements exactly one: the
                                 # `f`-and-parameter-names law language it and
                                 # symbolic.py parse. A claim declared under a
                                 # different one (mathema.data's, say) is
                                 # recognized and excluded by check_conjectures,
                                 # not misadjudicated as this one.
    funcs: dict = field(default_factory=dict)
    # extra function letters the law may apply, mapped to their callables:
    # {"g": other_fn} lets a law relate two implementations, f(x) == g(x).
    # `f` is always implicitly bound to the function under adjudication.
    # In a record this map is carried as meta["mathema.funcs"] (spec keys,
    # not callables), since the declared-claim field set is fixed.
    domain: dict = field(default_factory=dict)
    # per-parameter bounds this claim is asserted over (declared-schema.md's
    # `domain` field), usually lifted from an inline quantifier by claim().
    free_vars: frozenset = field(default_factory=frozenset)
    # domain keys with no real parameter to match; a claim-text `let
    # name in bounds` binding (grammar.extract_let_bindings), e.g. a
    # gauge-invariance claim's arbitrary shift constant. check_conjectures()
    # exempts these from its real-parameter-only domain-key check, but a
    # free variable's own declared bound is otherwise inert on the derive
    # route: only real parameters reach _domain_assumptions/the corner-
    # evaluation sign machinery, so this only helps a claim whose truth
    # doesn't depend on the free variable's exact range (unlike `let`'s
    # alias form, which substitutes an existing real parameter's own
    # already-bounded symbol and so has no such gap).
    # Empty means asserted without restriction.
    ambiguous_diff_vars: frozenset = field(default_factory=frozenset)
    # literal denominator names (grammar.extract_diff_fraction_sugar's
    # `d(<expr>/d<var>)` fraction sugar guessed at differentiation,
    # `dh`, not the stripped `h`. check_conjectures() checks these
    # against fn's own real parameter names once known: a real
    # collision (the literal name IS a parameter, e.g. a
    # gibbs_free_energy(dh, t, ds)-shaped function) means the guess was
    # never safe to make, and the claim is skipped:misspecified rather
    # than silently guessing wrong. Empty means the claim's `d(...)`
    # calls (if any) never used the fraction spelling at all.
    pins: list = field(default_factory=list)
    param_pins: dict = field(default_factory=dict)
    # `let <parameter> be None|True|False` bindings (grammar.
    # ParameterPin): the value each named parameter is passed at on
    # every call the claim makes. A number spelled the same way is a
    # single-point `let` bound in `domain`/`free_vars`, which reads as a
    # pin too when the name is a real parameter of a library function.
    meta: dict = field(default_factory=dict)   # declared extension data
                                 # (the spec's own meta object, e.g.
                                 # {"concepts": [...]}), carried onto
                                 # the claim's probe unchanged, per the
                                 # spec's pass-through rule
    # counterexamples already on record, replayed before any sampling so a
    # past falsification stays caught forever (cdd.md step 6: re-verification
    # is also a regression check). Each pin: {"args": [...], "aux": {...}}
    # with exact values, not display strings.
    tolerance: float | ToleranceKind | None = None
    # how close counts as equal (declared-schema.md's `tolerance` field;
    # an equivalence's or a single `~=`'s may name its kind,
    # `_tolerance.ToleranceKind`;
    # no spec-level default). Also what `ε`/`eps`/`epsilon` resolves to
    # inside a law's own text (grammar.py/symbolic.py), so
    # `abs(f(x) - g(x)) <= ε` reads exactly like the mathematical
    # convention it's borrowed from.
    negated: bool = False
    # a domain-safety predicate claim stated in its grammar not-form
    # (`not is_pole_safe(x)`): the relation stays the positive
    # predicate every dispatch site matches on, and adjudication
    # inverts the family's decision, the evidence that falsifies the
    # positive claim is exactly what proves the negation.
    assuming: str = ""
    # raw text of a claim's own `assuming <...>,` prefix (grammar.
    # extract_assuming_clause), keyword included; empty string means
    # the claim had no such section. Held verbatim here and interpreted
    # at adjudication time by `_interpret_assumption`, which needs the
    # sibling claims and the function's facts: a relation (or `and`-
    # joined conjunction) constrains the region both routes work over,
    # `is_defined(f)`/`f is defined` resolves to the function's own
    # definedness region and is pinned into the statement, a bare
    # sibling name borrows that claim's relation, and `<name> holds` /
    # `<name> is proven` consults the referenced claim's verdict and
    # caps this claim's own.
    outcome: str = ""
    # raw text of a claim's own trailing `=> <...>` suffix (grammar.
    # extract_outcome_clause), captured verbatim. Unlike `assuming`,
    # nothing reads this yet, the parser round-trips it and no
    # adjudication consults it. Empty string means no such section.
    pseudo_infinity: float | None = None
    # the authored `let |inf| be v`, the claim level of the operational
    # infinity (P6): how far the computation (the probe route and the
    # float companion) runs along an unbounded direction, applied
    # symmetrically (records.pseudo_infinity_range). The derive route
    # never reads it (P1). Part of the claim's text, and so of its
    # identity, only where it bounds an unbounded direction (P8).
    resolved_pseudo_infinity: "PseudoInfinity | None" = field(
        default=None, compare=False)
    # the operational infinity that applies after resolution, claim >
    # function > MATHEMA_PSEUDO_INFINITY (records.resolve_pseudo_infinity),
    # with its source; set only on check_conjectures' working copy and
    # read through records.operational_range. Output, never identity
    # (P7): no renderer or fingerprint reads it.
    overflow_safe: tuple = field(default=(), compare=False)
    # the `(lhs, relation, rhs)` links of the function's own recorded
    # `is_overflow_safe` region, from the claims adjudicated beside
    # this one; set only on check_conjectures' working copy, read by
    # the `is_defined` probe to keep its points inside that region
    links: list = field(default_factory=list)
    # a chained comparison's pairwise links, each an (lhs, rel, rhs)
    # triple (grammar.split_relation_chain); empty for an ordinary
    # single-relation claim. When present, the claim is the CONJUNCTION
    # of its links; proven iff every link is, falsified if any link
    # is, and lhs/rel/rhs hold the first link so every single-link
    # consumer keeps working unchanged.
    written: str = ""
    # the claim as its author wrote it, domain included, where `raw` holds
    # only the law a stored row keeps beside its domain
    raw: str = ""
    # the claim's original law text, before parsing (provenance, and the
    # source `check_conjectures` re-resolves the matrix sugar from when
    # the function's signature reveals a matrix the claim text alone did
    # not). Empty for a Conjecture built directly rather than via claim().
    scope_bound: frozenset = field(default_factory=frozenset)
    # the call names that are the function under test itself
    # (`midpoint(a, b)` for f = midpoint): no `let` renders for them
    under_test: frozenset = field(default_factory=frozenset)
    # the `funcs` names check_conjectures resolved from f's module or the
    # calling scope rather than from an explicit `funcs=`/`let` binding.
    # Their text stays the bare call name, which resolves the same way
    # when the claim is rebuilt, so rendering adds no `let` for them.
    trials: "int | None" = None
    # the claim's own trial budget (`claim(..., trials=)`, a claims
    # file's `trials:`), which may exceed the usual limit; None uses the
    # caller's. A finite domain whose point count is within it is swept
    # in full on the computation line.


class InvalidConjecture(ValueError):
    """Raised by `claim()` when a law's text doesn't parse into a valid
    `Conjecture` (bad syntax, an unrecognized relation, ...)."""


class CanonicalTextError(InvalidConjecture):
    """Raised by `spec.canonical_claim_text` when the text it rendered
    for a claim does not read back as that claim (another string
    literal value, another statement, or text that does not parse), so
    the claim has no stored text and no record is written for it.

    `claim_name` is the claim's name, `problem` says how the text
    fails to read back, and `text` is the text rendered; each is None
    when not given."""

    def __init__(self, message: str = "", *, claim_name: "str | None" = None,
                 problem: "str | None" = None, text: "str | None" = None):
        super().__init__(message)
        self.claim_name = claim_name
        self.problem = problem
        self.text = text


class ConflictingDomainBinding(InvalidConjecture):
    """Raised by `claim()` when the same name is given a domain both by
    a leading `let name be bounds` and an ordinary `for name in bounds`
    in the same law, two different declared bounds for one name, with
    no principled way to silently prefer one over the other. Distinct
    from a `let name be bounds` name that merely turns out, once a
    specific function is checked, to already be a real parameter with
    no separate `for` of its own in this claim; that case has only one
    declared bound to begin with, so `check_conjectures()` accepts it
    (and says so in the resulting note) rather than raising."""


def claim(law: str, name: str | None = None, source: str = "user",
         route: str = "best", grammar: str = GRAMMAR,
         funcs: dict | None = None, tolerance: float | None = None,
         pseudo_infinity: float | None = None,
         meta: dict | None = None,
         matrix_names: frozenset = frozenset(),
         trials: "int | None" = None) -> Conjecture:
    """The simple way to state a claim: one string, relation included.

        claim("f(-x) = -f(x)")
        claim("f(x)^2 ≥ 0")
        claim("min(x) <= f(x, alpha)", name="lower_bound")
        claim("f(x) == g(x) / log(2)", funcs={"g": nats_version})
        claim("raises(f(x), ValueError)")
        claim("let m = m1, for m1 in [0.1,1000], x1 in [-100,100], x2 in [-100,100],"
              " f(m,x1,m,x2) == (x1+x2)/2")
        claim("let g = pkg.mod.func1, for x in (0,100], g(x) >= 0")
        claim("let c be [-1e6,1e6], for dh in [-1e6,1e6], t in [0,1000], ds in [-1e6,1e6],"
              " d(f(dh+c,t,ds), t) == d(f(dh,t,ds), t)")

    Spellings are normalized by grammar.py (^ is power, = reads as ==,
    Unicode ≤ ≥ − · × π accepted), so equivalent spellings are the same
    statement. Accepted relations: ==, <=, >=, plus the raises(...)
    predicate and the family-derive-only `is_pole_safe(param)`/`is_number_set_safe(param)`
    predicates (no `f(...)` wrapper; these are facts about param's own
    declared domain, not fn's return value). `route` defaults to "best",
    which cascades: the fast proof attempt, then the extensive strategy
    ladder, then probing, and the output record names whichever route
    actually settled it. "derive" makes the fast proof attempt only; a
    claim it cannot decide still falls through to probing, with the
    derive attempt's status kept in `meta["mathema.derive_status"]`.
    "probe" samples only (seeded, verdict `holds`/`falsified`) ("auto" is retired, not a
    legacy spelling of "best"). A derive proof is the mathematics in
    exact arithmetic; `mathema.check` pairs it with a `<name>[float]`
    companion claim about the computation, and "derive:math_only"
    reports the mathematics line only: the computation and its policy
    rows are outside its remit. the safety predicates always adjudicate on the examine route
    regardless of the route passed in. A
    leading `let name = expr, ...` (see grammar.extract_let_bindings)
    substitutes each name for `(expr)` everywhere later in the law,
    e.g. binding one fresh name to two real parameters, forcing them
    equal, or, when `expr` is a bare dotted path, binds a callable
    letter (like `g` above) the same way an explicit `funcs=` entry
    would, without needing one; `let name be bounds` instead declares a
    genuinely free variable (no real parameter to alias, e.g. a gauge-
    invariance claim's arbitrary shift constant), `be`, not `in`, so
    it never reads like a `for` binding, exempted from the usual
    real-parameter-only domain-key check. If `name` also turns out to be
    a real parameter of whichever function is checked, with no separate
    `for name in ...` of its own in this same claim, that's harmless
    (there's still only one declared bound) and adjudicates like an
    ordinary `for`, noted in the result rather than treated as an error;
    declaring the *same* name via both `let ... be ...` and
    `for ... in ...` in one claim, though, raises `ConflictingDomainBinding`
    immediately; two different bounds for one name has no principled
    default to pick silently. `trials` is the claim's own trial
    budget, a positive whole number, which may exceed the usual limit.

    Inside a run scope (`_run_scope.run_scope`) a claim stated again with
    the same text and arguments is parsed once for the run; each call
    gets its own copy of the parse."""
    _check_tolerance(tolerance)
    from ._scan import dunder_name
    reached = dunder_name(law) if isinstance(law, str) else None
    if reached is not None:
        # refused before any part of the text is read or evaluated
        raise InvalidConjecture(
            f"the name {reached!r} is not claim syntax: a claim never "  # :draft
            f"reaches a name that begins with two underscores (in {law!r})")
    from . import _run_scope
    kept = _run_scope.kept("claims")
    if kept is not None:
        key = _claim_cache_key(law, name, source, route, grammar, funcs,
                               tolerance, pseudo_infinity, meta,
                               matrix_names, trials)
        if key is not None:
            hit = kept.get(key)
            if hit is None:
                hit = kept[key] = _claim_parse(
                    law, name, source, route, grammar, funcs, tolerance,
                    pseudo_infinity, meta, matrix_names, trials)
            return _claim_copy(hit)
    return _claim_parse(law, name, source, route, grammar, funcs, tolerance,
                        pseudo_infinity, meta, matrix_names, trials)


def _check_tolerance(tolerance) -> None:
    """Refuse a bare declared tolerance that is not a finite number at
    least 0 (an infinity, a NaN, a negative number), with the reason;
    a tolerance kind and None pass."""
    import math as _math
    if tolerance is None or isinstance(tolerance, (ToleranceKind, dict)) \
            or isinstance(tolerance, bool):
        return
    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError):
        return
    if not _math.isfinite(value) or value < 0:
        raise InvalidConjecture(
            f"a declared tolerance is a finite number at least 0; "  # :draft
            f"tolerance={tolerance!r} is not")


def _claim_copy(cj: Conjecture) -> Conjecture:
    """Intent:
        A copy of a parsed claim that its holder may change without
        touching `cj`: every dict and list field is a new container
        (holding the same members, which nothing changes in place), and
        `meta` is copied all the way down.
    """
    import copy
    from dataclasses import fields
    out = copy.copy(cj)
    for f in fields(cj):
        value = getattr(cj, f.name)
        if isinstance(value, dict):
            setattr(out, f.name, dict(value))
        elif isinstance(value, list):
            setattr(out, f.name, list(value))
    out.meta = copy.deepcopy(cj.meta)
    return out


def _plain(value) -> bool:
    """Whether `value` is built only of strings, numbers, booleans,
    None, and lists, tuples and dicts of those."""
    if value is None or isinstance(value, (str, int, float)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    return False


def _claim_cache_key(*args) -> "str | None":
    """Intent:
        The run-scope key of one `claim()` call: its arguments' `repr`
        (which tells 1 from 1.0 and True, a list from a tuple, and keeps
        a dict's order), or None when an argument is not plain data
        (`_plain`) or a reading context is set that changes how claim
        text parses (a matrix or constant reading, an exception scope).
    """
    from . import grammar as _grammar
    from .policy import _SCOPE as _policy_scope
    if (_grammar._BAR_MATRICES.get() or _grammar._ORDERED_MATRICES.get()
            or _grammar._SHADOWED_CONSTANTS.get()
            or _grammar._RENDER_MATRICES.get()
            or _policy_scope.get() is not None):
        return None
    law, *rest = args
    if not isinstance(law, str):
        return None
    matrix_names = rest[-2]
    rest[-2] = sorted(matrix_names) if isinstance(
        matrix_names, frozenset) and all(isinstance(m, str)
                                         for m in matrix_names) else object()
    if not all(_plain(a) for a in rest):
        return None
    return repr((law, *rest))


def _claim_parse(law: str, name: str | None, source: str, route: str,
                 grammar: str, funcs: dict | None, tolerance: float | None,
                 pseudo_infinity: float | None, meta: dict | None,
                 matrix_names: frozenset,
                 trials: "int | None") -> Conjecture:
    """Intent:
        `claim`'s reading of one law text with its arguments, with no
        run-scope sharing.
    """
    if trials is not None:
        if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
            raise InvalidConjecture(
                f"trials must be a positive whole number, got {trials!r}")
        made = claim(law, name, source, route, grammar, funcs, tolerance,
                     pseudo_infinity, meta, matrix_names)
        return _dc_replace(made, trials=trials)
    first = _claim(law, name, source, route, grammar, funcs, tolerance,
                   pseudo_infinity, meta, matrix_names)
    if "|" not in blank_strings(law):
        return first
    # bars around a matrix are its determinant: once the claim's own
    # domain has said which names are matrices, the text is read again
    # with that known, keeping the first reading's name
    mats = frozenset(matrix_names) | linalg.declared_matrix_names(first.domain)
    if not mats:
        return first
    from .grammar import bars_over_matrices
    with bars_over_matrices(mats):
        return _claim(law, name if name is not None else first.name, source,
                      route, grammar, funcs, tolerance, pseudo_infinity,
                      meta, matrix_names)


def _premise_in_the_grammar(premise: str, law: str) -> None:
    """Intent:
        Refuse, with `InvalidConjecture`, a premise that is not an
        expression of the claim grammar: every node one of
        `_ALLOWED_NODES` (with `in` and `not in` beside them), an
        attribute only a non-underscore field of a plain name or `.T`,
        and a call only of a bare name.
    """
    try:
        tree = ast.parse(premise, mode="eval")
    except SyntaxError as e:
        raise InvalidConjecture(f"the premise {premise!r} is not an "  # :draft
                                f"expression (in {law!r})") from e
    allowed = _ALLOWED_NODES + (ast.In, ast.NotIn, ast.Attribute)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise InvalidConjecture(
                f"{type(node).__name__} is not allowed in a premise "  # :draft
                f"(in {law!r})")
        if isinstance(node, ast.Attribute) and (
                node.attr.startswith("_")
                or not (node.attr == "T" or isinstance(node.value, ast.Name))):
            raise InvalidConjecture(
                f"the attribute {node.attr!r} is not read in a premise "  # :draft
                f"(in {law!r})")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise InvalidConjecture(
                f"only a named function is called in a premise (in {law!r})")  # :draft


def _claim(law: str, name: str | None, source: str, route: str,
           grammar: str, funcs: dict | None, tolerance: float | None,
           pseudo_infinity: float | None, meta: dict | None,
           matrix_names: frozenset) -> Conjecture:
    """Intent:
        `claim`'s parse of one law text, under whatever bar reading
        `grammar.bars_over_matrices` has set.
    """
    # "auto" is fully retired (the word stays free for automatic
    # differentiation): it is NOT a legacy alias, an "auto" route
    # reaches adjudication as an unknown route and skips loudly.
    # A safety predicate is a computation fact: whatever route the
    # author passed, it is examined through the full structural +
    # empirical cascade, and the record reports which mechanism
    # decided (the examine route). That normalization happens after
    # parsing, once the relation is known, see below.
    if "#" in blank_strings(law):
        raise InvalidConjecture(
            f"`#` has no meaning in a claim and would silently cut off "
            f"everything after it; remove it (a comment belongs outside "
            f"the claim text): {law.strip()!r}")
    if ":=" in blank_strings(law).replace("=:=", "   ").replace("≡", " "):
        raise InvalidConjecture(
            f"`:=` states a definition, which a claim never holds: a "
            f"runtime's missing values are stated under its key's "
            f"`defines:` (`missing := {{null, nan}}`), and a binding "
            f"states its type after a colon, `x in [0, 1] : float`: "
            f"{law.strip()!r}")
    from .policy import parse_policy, policy_text
    stated_policy = parse_policy(law)
    if stated_policy is not None:
        # a policy claim: what f does with a value that is not there
        if stated_policy.premise:
            _premise_in_the_grammar(stated_policy.premise, law)
        text = policy_text(stated_policy)
        body = policy_text(stated_policy, premise=False)
        selector, _, word = body.partition(") ")
        return Conjecture(
            name=name or re.sub(r"\W+", "_", text).strip("_"),
            lhs=selector + ")" if word else body, rhs=word, relation="policy",
            source=source,
            route="probe" if route == "best" else route, grammar=grammar,
            meta=dict(meta or {}),
            assuming=(f"assuming {stated_policy.premise}" if stated_policy.premise
                      else ""),
            raw=text)
    absent_gate = re.match(r"^\s*is_absent_safe\s*\(\s*([A-Za-z_]\w*)\s*\)\s*$", law)
    if absent_gate:
        # the absence gate reads as the missing one does, over the other kind
        target = absent_gate.group(1)
        return Conjecture(
            name=name or f"is_absent_safe[{target}]", lhs=target, rhs="",
            relation="is_absent_safe", source=source,
            route="examine" if route == "best" else route, grammar=grammar,
            meta=dict(meta or {}), raw=law)
    try:
        text, ambiguous_diff_vars = extract_diff_fraction_sugar(law.strip())
    except UnreadableSpelling as e:
        said = str(e)
        if law.strip() not in said:
            said = f"{said}, in the claim {law.strip()!r}"
        raise InvalidConjecture(said) from e
    # outcome section: stripped first, on raw text, extract_outcome_
    # clause recognizes any accepted "implies" spelling directly rather
    # than relying on normalize() to have unified them, so it never has
    # to wait its turn in the retry loop below. Stub only: captured
    # verbatim, no semantics read it yet.
    outcome, text = extract_outcome_clause(text)
    # let/for/assuming section order: extract_let_bindings and
    # extract_assuming_clause only ever fire on text literally starting
    # with "let"/"assuming" (never misreading a bare trailing "name =
    # expr" statement as a let-continuation, since that shape is only
    # ever a continuation of an *already-found* let run), and
    # split_quantifier only fires on text literally starting with "for",
    # so retrying all three, each on whatever's left after the
    # others last ran, correctly finds any relative ordering of them
    # (`for ..., let ..., statement`, `assuming ..., for ..., let ...,
    # statement`, ...) exactly as readily as today's fixed `let ...,
    # for ..., statement` one, with no change to any of their own entry
    # conditions or internal logic. Loop terminates by construction:
    # each iteration either makes progress (text changes) or breaks
    # immediately.
    let_funcs: dict = {}
    let_domain: dict = {}
    dom: dict = {}
    aliases: dict = {}
    assuming = ""
    let_pseudo_inf: float | None = None
    while True:
        prev = text
        try:
            new_assuming, text = extract_assuming_clause(text)
        except UnreadableSpelling as e:
            said = str(e)
            if law.strip() not in said:
                said = f"{said}, in the claim {law.strip()!r}"
            raise InvalidConjecture(said) from e
        if new_assuming is not None:
            if not new_assuming.strip()[len("assuming"):].strip():
                raise InvalidConjecture(
                    f"`assuming` has no premise before its comma: state "
                    f"one (`assuming x > 0, ...`) or drop the keyword: "
                    f"{law.strip()!r}")
            assuming = (_conjoin_assuming(assuming, new_assuming, law)
                        if assuming else new_assuming)
        try:
            (new_funcs, new_free_domain, text, new_aliases,
             new_pseudo_inf) = extract_let_bindings(text)
        except InvalidDomain as e:
            raise InvalidConjecture(str(e)) from e
        let_funcs.update(new_funcs)
        let_domain.update(new_free_domain)
        aliases.update(new_aliases)
        if new_pseudo_inf is not None:
            if (let_pseudo_inf is not None
                    and let_pseudo_inf != new_pseudo_inf):
                raise InvalidConjecture(
                    "the operational infinity is bound twice with "
                    "different ranges")
            let_pseudo_inf = new_pseudo_inf
        try:
            text = normalize(text)
        except UnreadableSpelling as e:
            said = str(e)
            if law.strip() not in said:
                said = f"{said}, in the claim {law.strip()!r}"
            raise InvalidConjecture(said) from e
        try:
            new_dom, text = split_quantifier(text)
        except DuplicateBinding as e:
            raise ConflictingDomainBinding(str(e)) from e
        except InvalidDomain as e:
            raise InvalidConjecture(str(e)) from e
        rebound = sorted(set(new_dom) & set(dom) - {"n"})
        if rebound:
            raise ConflictingDomainBinding(
                f"{rebound} bound by two quantifiers in the same claim; "
                f"give each name one domain")
        dom.update(new_dom)
        if text == prev:
            break
    double_bound = sorted(set(let_domain) & set(dom))
    if double_bound:
        raise ConflictingDomainBinding(
            f"{double_bound} declared with both 'let ... be ...' and "
            f"'for ... in ...' in the same claim, pick one")
    # a `for` clause processed in an earlier retry-loop iteration, before
    # this claim's `let <alias> = <real name>` was even found, can commit
    # a domain key literally spelled the same as that alias
    # (`for m in [...], let m = m1, ...`), silently binding the
    # declared domain to the alias, not the real parameter it resolves
    # to, since the domain key is already committed by the time the
    # alias is known. Only reachable now that `for` can precede
    # `let`, caught here
    # rather than left to silently produce a domain key that can never
    # match a real parameter.
    aliased_domain_keys = sorted(set(aliases) & set(dom))
    if aliased_domain_keys:
        raise ConflictingDomainBinding(
            f"{aliased_domain_keys} used as a 'for ... in ...' binding name "
            f"before its own 'let {aliased_domain_keys[0]} = "
            f"{aliases[aliased_domain_keys[0]]}' alias was resolved, "
            f"write the real name ({aliases[aliased_domain_keys[0]]!r}) in "
            f"the 'for' clause instead, or move the 'let' earlier")
    from .grammar import ParameterPin
    param_pins = {k: v.value for k, v in let_domain.items()
                  if isinstance(v, ParameterPin)}
    let_domain = {k: v for k, v in let_domain.items() if k not in param_pins}
    dom = {**let_domain, **dom}
    prime_problem = unexpanded_prime_message(text)
    if prime_problem is not None:
        raise InvalidConjecture(prime_problem)
    from .grammar import fold_none_spellings
    text = fold_none_spellings(text)
    from . import domain_relations
    try:
        between = domain_relations.parse(
            text, frozenset({*dom, *let_funcs, *aliases, *param_pins}))
    except domain_relations.InvalidDomainRelation as e:
        raise InvalidConjecture(str(e)) from e
    if between is not None:
        # a relation between two domains (`A subset B`) states nothing
        # about f, so it binds no variable and takes no premise
        if dom or assuming or let_funcs or aliases or param_pins:
            raise InvalidConjecture(
                f"a relation between domains takes no quantifier, premise "
                f"or binding; state `{between.text()}` on its own: "
                f"{law.strip()!r}")
        stated = between.text()
        first = between.relations[0].left.text
        return Conjecture(
            name=name or re.sub(r"\W+", "_", stated).strip("_"),
            lhs=first, rhs=stated[len(first):].strip(),
            relation=domain_relations.RELATION, source=source,
            route="derive" if route == "best" else route, grammar=grammar,
            meta=dict(meta or {}), raw=stated, written=law.strip())
    r = parse_raises(text)
    ds = None if r is not None else parse_domain_safety(text)
    negated = False
    links: list = []
    rhs_bound = None
    if r is not None:
        lhs, exc = r
        rel, rhs = "raises", (exc or "")
    elif ds is not None:
        rel, lhs, rhs = ds[0], ds[1], ""
        if rel.startswith("not "):
            rel, negated = rel[4:], True
    else:
        section = _MISCASED_SECTION.match(text)
        if section is not None:
            raise InvalidConjecture(
                f"section keywords are lowercase: write "
                f"`{section.group(1).lower()}`, not `{section.group(1)}`, "
                f"in {law.strip()!r}")
        # a residual top-level comma is a comma-joined relation pair
        # (`f >= 1, f <= 4`), ambiguous with the section-separator comma
        # (and parsing as a bare tuple, which no relation split would
        # flag), refuse with the actionable spelling up front
        if len(_split_commas(text)) > 1:
            raise InvalidConjecture(
                "a claim carries one relation: state each as its own "
                "claim, or use a chained comparison (a <= b <= c)")
        # a top-level implication arrow that survived to here is not
        # outcome grammar (that shape is `=> self.<claim>`, stripped
        # off raw text up front) and not an assuming pin (those live in
        # the assuming section, already extracted), left in place it
        # would silently become part of one side's expression text, a
        # different claim than the author wrote
        if _split_top_level(text, ("=>",)) is not None:
            raise InvalidConjecture(
                "'=>' reads as an outcome clause and takes a claim "
                "reference (`=> self.<claim_name>`); to make one "
                "relation conditional on another, state the premise "
                "as `assuming <relation>, <statement>`")
        membership = split_membership(text)
        if membership is not None:
            lhs, rel, rhs = membership
            rhs_bound = _membership_bound(rhs)
            chain = _membership_as_chain(lhs, rel, rhs_bound)
            if chain is not None:
                # `f(x) in [0, 1]` is the chain `0 <= f(x) <= 1`, which
                # every route already reads; the membership spelling
                # is sugar for it, and the chain is the canonical text
                text, membership, rhs_bound = chain, None, None
        if membership is None:
            try:
                links = split_relation_chain(text)
            except NoRelation as e:
                planned = families.planned_family_note(text)
                raise InvalidConjecture(
                    str(e) if planned is None else f"{e}; {planned}"
                ) from e
            lhs, rel, rhs = links[0]
            if len(links) == 1:
                links = []
    # a residual `|` is a bar the grammar could not pair with another,
    # and left in place it reaches rendering as unparseable text
    for _side in ((lhs,) if rhs_bound is not None else (lhs, rhs)):
        if _side and "|" in blank_strings(_side):
            raise InvalidConjecture(
                f"the bars in {_side!r} do not pair up. Each opening bar "
                f"needs a closing one; abs(...), norm(...) and det(...) "
                f"are the call spellings of the same quantities.")
    # type-aware matrix sugar: `A^T` -> `A.T`, `|A|` -> `det(A)`,
    # `A^-1` -> `inv(A)`, but only for names known to be matrices, from
    # this claim's own domain or supplied by a caller holding the
    # function's signature. A scalar operand keeps power / abs /
    # reciprocal, so the reading is decided by the type, never guessed.
    mat_names = frozenset(matrix_names) | linalg.declared_matrix_names(dom)
    if mat_names:
        lhs = linalg.apply_matrix_sugar(lhs, mat_names)
        if rhs:
            rhs = linalg.apply_matrix_sugar(rhs, mat_names)
    # every side of a relation is an expression: text left over from a
    # malformed relation (`1 +`, `(`, the `= 1` that `===` splits into)
    # is refused here with the claim named, not left to surface as a
    # SyntaxError wherever the side is next parsed
    if r is None and ds is None:
        for _lhs, _rel, _rhs in (links or [(lhs, rel, rhs)]):
            for _side in ((_lhs,) if rhs_bound is not None else (_lhs, _rhs)):
                try:
                    ast.parse(_side, mode="eval")
                except SyntaxError:
                    command = _LATEX_COMMAND.search(blank_strings(_side))
                    if command is not None:
                        raise InvalidConjecture(
                            f"the LaTeX command `{command.group(0)}` has no "
                            f"meaning in the claim grammar (in the claim "
                            f"{law.strip()!r})") from None
                    raise InvalidConjecture(
                        f"cannot read {_side.strip()!r} as an expression "
                        f"in the claim {law.strip()!r}") from None
                problem = _unreadable_side(_side)
                if problem is not None:
                    where = ("" if _D_AT_SENTINEL in _side
                             else f"in {_side.strip()!r}, ")
                    raise InvalidConjecture(
                        f"{problem} ({where}claim {law.strip()!r})")
    # the record's grammar names the linear-algebra dialect when the
    # claim uses the matrix vocabulary: informative only (a reader sees
    # the parsing was matrix-aware), never required to round-trip, the
    # canonical statement re-parses under base `mathema` on its own.
    if grammar == GRAMMAR and linalg.mentions_matrix_ops(lhs, rhs):
        grammar = f"{GRAMMAR}/linalg"
    elif grammar == GRAMMAR and any(getattr(b, "base_type", None) == "L"
                                    for b in (*dom.values(), rhs_bound)):
        # the language dialect: a claim that writes a language, as a
        # domain or on the right of `in`, is read with the language
        # vocabulary; a finite-set domain stays
        # the base grammar, and the matrix dialect wins when both apply
        grammar = f"{GRAMMAR}/language"
    if pseudo_infinity is not None:
        # the keyword magnitude is read as `let |inf| be` reads its own,
        # a (lo, hi) pair as two finite numbers with lo < 0 < hi
        from .records import checked_pseudo_infinity
        pseudo_infinity = checked_pseudo_infinity(pseudo_infinity)
    if let_pseudo_inf is not None:
        from .records import pseudo_infinity_range
        if (pseudo_infinity is not None
                and pseudo_infinity_range(pseudo_infinity)
                != pseudo_infinity_range(let_pseudo_inf)):
            raise InvalidConjecture(
                "pseudo_infinity stated twice: the let binding and the "
                "keyword argument disagree")
        pseudo_infinity = let_pseudo_inf
    accepted_spelling = None
    if rel in families.RETIRED_FAMILY_NAMES:
        accepted_spelling, rel = rel, families.current_family_name(rel)
    if name is not None and families.current_claim_name(name) != name:
        accepted_spelling = accepted_spelling or families.claim_base_name(name)
        name = families.current_claim_name(name)
    if accepted_spelling is not None:
        meta = {**(meta or {}), "mathema.accepted_spelling": accepted_spelling}
    if rel in routes.examine_predicates():
        # the examine normalization promised above: computation
        # facts always run the full cascade; a declared derive/probe/
        # best on a safety predicate is advisory and folds here
        route = "examine"
    if name is None and rel in routes.examine_predicates():
        # a bare predicate claim gets the canonical bracketed name the
        # rest of the system keys on (`is_pole_safe[x]`), the name a
        # suggestion would have carried, so family dispatch and the
        # call-form rebuilders read hand-written and suggested claims
        # identically; a negated predicate is a different claim and
        # gets its own name, never the positive row's
        name = f"{'not_' if negated else ''}{rel}[{lhs}]"
    if name is None:
        name = auto_claim_name(text)
    bound_funcs = {**let_funcs, **(funcs or {})}
    from ._claim_reach import path_refusal
    for bound_name, ref in bound_funcs.items():
        refused = path_refusal(ref) if isinstance(ref, str) else None
        if refused is not None:
            raise InvalidConjecture(
                f"{bound_name} = {ref}: {refused}, in the claim "
                f"{law.strip()!r}")
    for unbound in _unbound_call_names(lhs, rhs, set(bound_funcs)):
        # a bare call name (`budget_line(...)`) is a function reference
        # awaiting scope resolution at check time; recording it now;
        # the name as its own placeholder value; lets the renderer
        # treat it as the function it is rather than refusing
        bound_funcs[unbound] = unbound
    tolerance = _read_claim_tolerance(tolerance, rel, law, (lhs, rhs),
                                      chained=bool(links))
    return Conjecture(name=name, lhs=lhs, rhs=rhs, relation=rel,
                      rhs_bound=rhs_bound,
                      source=source, route=route, grammar=grammar,
                      funcs=bound_funcs, domain=dom,
                      free_vars=frozenset(let_domain),
                      ambiguous_diff_vars=ambiguous_diff_vars, tolerance=tolerance,
                      negated=negated, assuming=assuming, outcome=outcome or "",
                      links=links, pseudo_infinity=pseudo_infinity,
                      param_pins=param_pins,
                      meta=dict(meta or {}), raw=law)


def _reads_as_number(text: str) -> bool:
    """Whether `text` reads as a finite number (`"1e-9"`)."""
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _read_claim_tolerance(tolerance, relation: str, law: str,
                          sides: "tuple" = (), chained: bool = False):
    """Intent:
        A claim's tolerance read (`_tolerance.read_tolerance`): a kind
        (`{rel: 1e-12, floor: 1e-15}`) becomes a `ToleranceKind`, which
        an equivalence `f =:= g` and a single approximate equality
        `a ~= b` take; a bare number is kept as written. `sides` are
        the claim's expressions, searched for `ε`.

    Raises:
        InvalidConjecture: text that does not read as a number (a kind
            written as a string, `"{abs: 0}"`); a mapping that is not
            one kind; a kind on a
            chain, on a claim that is neither `=:=` nor `~=`, or on a
            claim whose text reads `ε` (`eps`, `epsilon`), the tolerance
            as one number.
    """
    from ._tolerance import read_tolerance
    if isinstance(tolerance, str) and not _reads_as_number(tolerance):
        raise InvalidConjecture(
            f"the tolerance {tolerance!r} is text that is not a number; "
            f"pass a number (tolerance=1e-9) or a mapping naming one kind "
            f"(tolerance={{'abs': 0}}, written {{abs: 0}} in a claims "
            f"file), in the claim {law.strip()!r}")
    try:
        read = read_tolerance(tolerance)
    except ValueError as e:
        raise InvalidConjecture(f"{e}, in the claim {law.strip()!r}") from None
    if not isinstance(read, ToleranceKind):
        return read
    if chained:
        raise InvalidConjecture(
            f"a tolerance kind ({read.text()}) applies to a single "
            f"`a ~= b` or `f =:= g`, not to a chain of relations, in the "
            f"claim {law.strip()!r}")
    if relation not in ("=:=", "~="):
        raise InvalidConjecture(
            f"a tolerance kind ({read.text()}) applies to a function "
            f"equivalence `f =:= g` or an approximate equality `a ~= b`; "
            f"a {relation} claim takes a bare number, in the claim "
            f"{law.strip()!r}")
    for side in sides:
        try:
            tree = ast.parse(side or "", mode="eval")
        except SyntaxError:
            continue
        if any(isinstance(n, ast.Name) and n.id in ("eps", "epsilon", "ε")
               for n in ast.walk(tree)):
            raise InvalidConjecture(
                f"{side.strip()!r} reads ε, the tolerance as one number, "
                f"and the tolerance {read.text()} is a kind, not one "
                f"number; write the bound out, or declare a bare "
                f"number, in the claim {law.strip()!r}")
    return read


def _membership_bound(rhs: str):
    """Intent:
        The domain a membership relation's right-hand side names
        (`L[slug]`, `[0, 1]`, `{"a", "b"}`, `Z`), read by the domain
        grammar, or None when the text is not a domain and the
        relation is value containment (`"<" not in f(s)`).
    """
    from .domain import InvalidDomain, parse_binding
    try:
        parsed = parse_binding(f"_ in {rhs}")
    except InvalidDomain:
        return None
    return None if parsed is None else parsed[1]


def _membership_member(value, bound, sizes: "dict | None" = None) -> bool:
    """Intent:
        Whether `value` is a member of a membership relation's
        right-hand side: a domain that states nothing about missing
        values admits none (`f(x) in [0, 1]` is false at a NaN), and one
        that lists a sentinel admits what it lists, resolved against the
        value tested (`nan in {missing}` on a float, and a `None` that
        f returns where its containers are realised in a runtime whose
        holes include null). A space (`R^(m,n)`)
        judges a container by its shape, a named axis at the size
        `sizes` binds to the name, then every entry the same way.
    """
    from . import _shapes
    from .domain import MissingDefaults, complete, domain_contains
    nothing = MissingDefaults(False, (), "value", annotated=False)
    if value is None and _NULL_IS_A_HOLE.get() \
            and not getattr(bound, "dims", ()):
        # the null hole of the runtime f's containers are realised in
        return domain_contains(value, complete(bound, nothing), slot=True)
    return _shapes.in_space(value, complete(bound, nothing), sizes)


def _membership_as_chain(lhs: str, rel: str, bound) -> "str | None":
    """Intent:
        The chained comparison a membership in a plain numeric
        interval reduces to (`f(x) in [0, 1]` -> `0 <= f(x) <= 1`,
        open endpoints strict), or None for any other right-hand
        side, including `not in`, which has no chain form.
    """
    from .domain import Interval
    if rel != "in" or not isinstance(bound, Interval):
        return None
    lo, hi = bound
    if not all(isinstance(v, (int, float)) for v in (lo, hi)):
        return None
    left = "<=" if getattr(bound, "closed_lo", True) else "<"
    right = "<=" if getattr(bound, "closed_hi", True) else "<"
    return f"{_num(lo)} {left} {lhs} {right} {_num(hi)}"


def _num(v) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


_NOT_CLAIM_SYNTAX = {
    ast.Lambda: "a lambda",
    ast.IfExp: "a conditional expression (`a if c else b`)",
    ast.Yield: "`yield`",
    ast.YieldFrom: "`yield`",
    ast.Await: "`await`",
    ast.NamedExpr: "an assignment expression (`:=`)",
    ast.JoinedStr: "an f-string",
    ast.Starred: "argument unpacking (`*`)",
    ast.Set: "a set literal",
}
_BITWISE_OPS = (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)


_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
_MISCASED_SECTION = re.compile(
    r"^\s*((?!for\b|let\b|assuming\b)(?i:for|let|assuming))\s")

_SPECIAL_CALL_SHAPES = {
    "d": "d(expr, var, ...) or d(expr, var, order)",
    "integrate": "integrate(expr, var) or integrate(expr, var, lo, hi)",
    "lim": "lim(expr, var, point)",
    "Sum": "Sum(expr, var, lo, hi)",
    "Prod": "Prod(expr, var, lo, hi)",
}


def _is_variable(node) -> bool:
    return isinstance(node, ast.Name) and node.id != _D_AT_SENTINEL


def _special_call_problem(node: ast.Call) -> str | None:
    """Intent:
        Why one call of a reserved form (`d`, `integrate`, `lim`, `Sum`,
        `Prod`) does not have that form's shape, or None when it does.
        Every variable slot must hold a plain name, and a derivative
        order must be a non-negative integer.
    """
    name, args = node.func.id, node.args
    shape = f"`{name}` is written {_SPECIAL_CALL_SHAPES[name]}"
    if name == "d":
        at = next((k for k, a in enumerate(args)
                   if isinstance(a, ast.Name) and a.id == _D_AT_SENTINEL),
                  len(args))
        diff = args[1:at]
        if not args or not diff or not _is_variable(diff[0]):
            return f"{shape}: each variable a plain name"
        for a in diff[1:]:
            if _is_variable(a):
                continue
            if not (isinstance(a, ast.Constant) and type(a.value) is int
                    and a.value >= 0):
                return (f"{shape}: each variable a plain name and an "
                        f"order a non-negative integer")
        pairs = args[at + 1:]
        if at < len(args):
            if not pairs or len(pairs) % 2:
                return "`d(...) @ {...}` needs one `name = value` per point"
            names = [p.id for p in pairs[::2] if _is_variable(p)]
            if len(names) != len(pairs) // 2:
                return "`d(...) @ {...}` assigns values to plain names only"
            if len(set(names)) != len(names):
                return (f"`d(...) @ {{...}}` gives "
                        f"{sorted({n for n in names if names.count(n) > 1})} "
                        f"two values")
        return None
    if name == "integrate":
        ok = ((len(args) == 2 and _is_variable(args[1]))
              or (len(args) >= 4 and (len(args) - 1) % 3 == 0
                  and all(_is_variable(a) for a in args[1::3])))
        return None if ok else f"{shape}, the variable a plain name"
    if name == "lim":
        ok = (len(args) in (3, 4) and _is_variable(args[1])
              and (len(args) == 3 or (isinstance(args[3], ast.Constant)
                                      and args[3].value in ("+", "-"))))
        return None if ok else f"{shape}, the variable a plain name"
    ok = len(args) == 4 and _is_variable(args[1])
    return None if ok else f"{shape}, the variable a plain name"


def _is_grammar_function(name: str) -> bool:
    """Whether `name` is one of the claim grammar's own functions (a
    reserved call form, a probe-route builtin, or a linalg reduction)
    rather than a function the claim names."""
    return (is_reserved(name) or name in _SAFE_FUNCS
            or name in linalg.CALL_KEYWORDS)


def _is_keyword_value(node: ast.AST) -> bool:
    """Whether `node` can be a keyword argument's value in a claim: a
    literal (a negative number included) or a bare name."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, (ast.Constant, ast.Name))


def _unreadable_side(side: str) -> str | None:
    """Intent:
        Why one side of a relation is not claim syntax, or None when it
        is. The side is Python expression text that already parses.

    Notes:
        An unparenthesised `and`/`or`/`not` heading a side means the
        author joined two relations: Python precedence would read
        `f(x) >= 1 and f(x) <= 2` as `f(x) >= (1 and f(x) <= 2)`, a
        different and usually vacuous claim. A parenthesised boolean
        (`f(a, b) == (a <= b)`) is a truth value and stays readable.
        Keyword arguments, bitwise operators and the other refused
        constructs have no reading in the claim grammar; accepting them
        would drop or reinterpret part of what the author wrote.
    """
    tree = ast.parse(side.strip(), mode="eval").body
    top_boolean = (isinstance(tree, ast.BoolOp)
                   or (isinstance(tree, ast.UnaryOp)
                       and isinstance(tree.op, ast.Not)))
    if top_boolean and tree.col_offset == 0:
        return ("`and`, `or` and `not` cannot join relations inside one "
                "claim: state each relation as its own claim, or write a "
                "bounded quantity as a chained comparison (`1 <= f(x) <= 2`); "
                "a boolean value needs its own parentheses")
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _SPECIAL_CALL_SHAPES):
            problem = _special_call_problem(node)
            if problem is not None:
                return problem
        what = _NOT_CLAIM_SYNTAX.get(type(node))
        if what is not None:
            return f"{what} is not claim syntax"
        if isinstance(node, ast.Call) and node.keywords:
            if any(k.arg is None for k in node.keywords):
                return "argument unpacking (`**`) is not claim syntax"
            called = node.func.id if isinstance(node.func, ast.Name) else ""
            words = [k.arg for k in node.keywords]
            if len(set(words)) != len(words):
                return "a keyword argument passed twice is not claim syntax"
            if called and not _is_grammar_function(called):
                # a function the claim names takes keywords as its own
                # callers pass them, each a literal or a name
                for k in node.keywords:
                    if not _is_keyword_value(k.value):
                        return (f"{k.arg}={ast.unparse(k.value)} is not "
                                "claim syntax: a keyword argument takes a "
                                "literal or a name")
                continue
            allowed = linalg.CALL_KEYWORDS.get(called, ())
            if any(w not in allowed for w in words):
                return ("keyword arguments are not claim syntax on the "
                        "grammar's own functions: the keywords are `axis=` "
                        "on sum, mean, prod, min, max, std, var, count, "
                        "median, cumsum, cumprod, cummax and cummin, and "
                        "`ddof=` on std and var; a function the claim "
                        "names takes its own")
        if isinstance(node, ast.Constant) and (
                isinstance(node.value, bytes) or node.value is Ellipsis):
            return f"the literal {ast.unparse(node)} is not claim syntax"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return ("`~` is not claim syntax; approximate equality is "
                    "written `~=` (or `≈`)")
        if isinstance(node, ast.BinOp) and isinstance(node.op, _BITWISE_OPS):
            return "bitwise operators are not claim syntax"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"the attribute {node.attr!r} is not claim syntax"
        if (isinstance(node, ast.Name) and node.id.startswith("__")
                and node.id != _D_AT_SENTINEL):
            return f"the name {node.id!r} is not claim syntax"
    return None


def _find_bare_reserved_name(src: str, param_names: set[str]) -> str | None:
    """The first reserved function name (`grammar.is_reserved()`, or a
    `_SAFE_FUNCS`-only name like `len`/`sum`) used as a bare value
    rather than a call, in claim-law text `src`, `None` if there
    isn't one, or `src` doesn't even parse (some other check reports
    that). A name in `param_names` is never flagged, reserved or not;
    a real function can have a parameter literally named `d`, and a
    claim referencing that real parameter bare is exactly correct usage,
    not a missing call. Checked once, early, in `check_conjectures()`'s
    own per-claim loop; before either route ever runs, so a
    misspecified claim (`f(x) == sin` typed instead of `f(x) == sin(x)`)
    gets one clear, route-independent verdict (`skipped:misspecified`)
    instead of each route separately discovering the identical mistake
    through its own, differently-shaped internal error path
    (`_validate`'s own `InvalidConjecture`, `try_prove`'s
    `NotSymbolic`)."""
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        return None
    call_func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in call_func_ids \
                and node.id not in param_names:
            if is_reserved(node.id) or node.id in _SAFE_FUNCS:
                return node.id
    return None


_ASSUMING_RELATIONS = (">=", "<=", ">", "<", "==", "!=")
_ASSUMING_VERDICT = re.compile(
    r"^([A-Za-z_]\w*(?:\.\w+)*)\s+(?:is\s+proven|holds)$")


def _parse_assuming_relation(part: str):
    """Intent:
        One assuming conjunct as (lhs, relation, rhs), parsed
        directly rather than through claim(), which doesn't accept the
        strict `<`/`>` an assuming clause legitimately uses. The text
        is normalized first (`^` to `**`, unicode relations to ascii).

    Notes:
        `None` when no top-level relation operator is found, or when
        the text's outermost operator, as Python reads it, is not a
        comparison by a relation (`k == 2 or k == 1` is an `or`, and
        `x == 1 if y else z` a conditional expression).
    """
    from types import SimpleNamespace
    from .grammar import normalize as _normalize
    part = _normalize(part.strip())
    if not _reads_as_one_relation(part):
        return None
    depth = 0
    i = 0
    while i < len(part):
        ch = part[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            for op in ("<=", ">=", "!=", "==", "~=", "<", ">"):
                if part.startswith(op, i):
                    # `<`/`>` must not be half of a two-char operator
                    if op in ("<", ">") and i + 1 < len(part) \
                            and part[i + 1] == "=":
                        continue
                    lhs, rhs = part[:i].strip(), part[i + len(op):].strip()
                    if not lhs or not rhs:
                        return None
                    if op == "~=":
                        # `a ~= b` is `abs(a - b) <= ε`
                        return SimpleNamespace(
                            lhs=f"abs(({lhs}) - ({rhs}))", relation="<=",
                            rhs="ε")
                    return SimpleNamespace(lhs=lhs, relation=op, rhs=rhs)
        i += 1
    return None


def _unbracketed(part: str) -> str:
    """Intent:
        An assuming conjunct with the brackets that enclose all of it
        removed, while what they enclose reads as one relation as
        Python reads it: `(k >= 2)` is `k >= 2`. A bracketed `and` or
        `or` keeps its brackets.
    """
    text = part.strip()
    while text.startswith("(") and text.endswith(")"):
        masked = mask_strings(text)[0]
        depth = 0
        for i, ch in enumerate(masked):
            depth += (ch in "([{") - (ch in ")]}")
            if depth == 0 and i < len(masked) - 1:
                return text
        inner = text[1:-1].strip()
        if not _reads_as_one_relation(normalize(inner)):
            return text
        text = inner
    return text


def _parse_assuming_links(part: str):
    """Intent:
        One assuming conjunct as its list of plain relations: a single
        relation gives one link, a chained comparison one link per
        adjacent pair, conjoined (`a < 0 < b` is `a < 0` and `0 < b`,
        through `grammar.split_relation_chain`, as a chained statement
        is read).

    Notes:
        `None` when the conjunct does not read as plain relations: no
        top-level relation, a chain `split_relation_chain` refuses (an
        equality inside a chain), or a side that is itself a
        comparison (`a < (0 < b)`).
    """
    from types import SimpleNamespace

    from .grammar import normalize as _normalize
    part = _unbracketed(part)
    text = _normalize(part.strip())
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        node = None
    if isinstance(node, ast.Compare) and len(node.ops) > 1:
        try:
            chain = split_relation_chain(text)
        except NoRelation:
            return None
        links = [SimpleNamespace(lhs=lhs, relation=rel, rhs=rhs)
                 for lhs, rel, rhs in chain]
    else:
        single = _parse_assuming_relation(part)
        if single is None:
            return None
        links = [single]
    for link in links:
        for side in (link.lhs, link.rhs):
            try:
                side_node = ast.parse(side, mode="eval").body
            except SyntaxError:
                continue
            if isinstance(side_node, ast.Compare):
                return None
    return links


#: the word an auto-generated claim name spells each relation with
_RELATION_WORDS = {"=:=": "equiv", "==": "eq", "~=": "approx", "!=": "ne",
                   "<=": "le", ">=": "ge", "<": "lt", ">": "gt", "=": "eq"}
_RELATION_TOKEN = re.compile(r"=:=|==|~=|!=|<=|>=|<|>|=")


def auto_claim_name(statement: str) -> str:
    """Intent:
        The name a claim takes when none is given: its normalized
        statement as a lowercase identifier, each relation spelled as a
        word (`f(x) >= 0` -> `f_x_ge_0`, `f(x) <= 0` -> `f_x_le_0`), cut
        at 40 characters.

    Notes:
        The name depends on the statement alone, never on the claim's
        position among others, so two distinct claims can name alike;
        the callers that key claims by name refuse that collision.
    """
    worded = _RELATION_TOKEN.sub(
        lambda m: f" {_RELATION_WORDS[m.group(0)]} ", statement)
    return re.sub(r"[^a-z0-9]+", "_", worded.lower()).strip("_")[:40] or "claim"


def _conjoin_assuming(first: str, second: str, law: str) -> str:
    """Intent:
        Two `assuming` clauses of one claim as the single clause that is
        their conjunction, in the order written:
        `assuming m >= 3`, `assuming n >= 3` -> `assuming m >= 3 and n >= 3`.

    Raises:
        InvalidConjecture: when either clause is not a relation or a
            matrix structure premise (or an `and` of them), since a
            definedness or lemma premise has its own clause shape and
            joining it to another with `and` would change what it says.
    """
    from . import matrices as _mtx
    from .grammar import parse_domain_safety

    def joinable(part: str) -> bool:
        if _parse_assuming_links(part) is not None \
                or _disjunction_link(part) is not None:
            return True
        parsed = parse_domain_safety(part.strip())
        return (parsed is not None and parsed[0] in _mtx.PROPERTIES
                and parsed[1].isidentifier())
    bodies = [re.sub(r"^assuming\s+", "", c.strip()) for c in (first, second)]
    for body in bodies:
        if "-->" in body or not all(joinable(part)
                                    for part in _split_top_and(body)):
            raise InvalidConjecture(
                f"two `assuming` clauses are joined only when both are "
                f"relations or structure premises; state the premises in one `assuming` clause, "
                f"joined with `and` (a bound on two dimensions can be "
                f"`assuming min(m, n) >= 3`): {law.strip()!r}")
    return "assuming " + " and ".join(
        f"({body})" if _joined_by_or(body) else body for body in bodies)


#: words that bind more loosely than `and` in a Python expression: one
#: of them outside brackets means a top-level ` and ` is not the
#: expression's outermost operator
_LOOSER_THAN_AND = re.compile(r"\b(?:or|if|else|lambda)\b")


def _premise_tree(text: str) -> "ast.expr | None":
    """Intent:
        `text` read as a Python expression with its string literals
        masked, or None when it does not parse as one (mathema syntax
        such as `|x|`, `~=` or `-->`).
    """
    masked = mask_strings(text.strip())[0]
    try:
        return ast.parse(masked, mode="eval").body
    except SyntaxError:
        return None


def _top_level_words(masked: str) -> set:
    """The words of `_LOOSER_THAN_AND` that stand outside every
    bracket in the string-masked text `masked`."""
    depth, outside = 0, []
    for ch in masked:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        outside.append(ch if depth == 0 and ch not in ")]}" else " ")
    return set(_LOOSER_THAN_AND.findall("".join(outside)))


def _split_top_and(text: str) -> list[str]:
    """Intent:
        An assuming clause as its conjuncts: split at ` and ` only when
        `and` is the clause's outermost operator, as Python reads it, and
        only at an ` and ` outside brackets and string literals.

    Notes:
        `and` binds tighter than `or` and a conditional expression, so
        `a and b or c` is `(a and b) or c`, one conjunct. Text that does
        not parse as Python is read the same way: a top-level `or`,
        `if` or `lambda` keeps the clause whole.
    """
    masked, literals = mask_strings(text)
    tree = _premise_tree(text)
    if tree is not None:
        if not (isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.And)):
            return [text.strip()] if text.strip() else []
        cuts = _and_keywords(masked, tree)
        if cuts is None:
            return [text.strip()]
        parts, start = [], 0
        for at in cuts:
            parts.append(masked[start:at])
            start = at + len("and")
        parts.append(masked[start:])
        return [unmask_strings(p, literals).strip() for p in parts if p.strip()]
    if _top_level_words(masked):
        return [text.strip()] if text.strip() else []
    parts, depth, start, i = [], 0, 0, 0
    while i < len(masked):
        ch = masked[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and masked.startswith(" and ", i):
            parts.append(masked[start:i])
            start = i + 5
            i += 5
            continue
        i += 1
    parts.append(masked[start:])
    return [unmask_strings(p, literals).strip() for p in parts if p.strip()]


def _and_keywords(masked: str, tree: ast.BoolOp) -> "list[int] | None":
    """Intent:
        The offsets in `masked` (the text `tree` was parsed from, with
        its strings masked) of each `and` joining the values of the
        top-level `and` in `tree`, or None when one of them stands
        inside brackets (`(a and b)` is one bracketed conjunct).
    """
    stripped = masked.strip()
    lead = len(masked) - len(masked.lstrip())
    lines = stripped.splitlines(keepends=True)

    def offset(lineno: int, col: int) -> int:
        before = sum(len(line) for line in lines[:lineno - 1])
        return lead + before + len(
            lines[lineno - 1].encode()[:col].decode(errors="ignore"))
    cuts = []
    for left, right in zip(tree.values, tree.values[1:]):
        lo = offset(left.end_lineno or left.lineno, left.end_col_offset or 0)
        hi = offset(right.lineno, right.col_offset)
        found = re.search(r"\band\b", masked[lo:hi])
        if found is None:
            return None
        at = lo + found.start()
        depth = 0
        for ch in masked[:at]:
            depth += (ch in "([{") - (ch in ")]}")
        if depth:
            return None
        cuts.append(at)
    return cuts


_RELATION_NODES = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _reads_as_one_relation(part: str) -> bool:
    """Intent:
        Whether the normalized conjunct `part` can be a relation (or a
        chain of relations) as Python reads it: an expression whose
        outermost operator is a comparison by `<`, `<=`, `>`, `>=`, `==`
        or `!=`. Text that does not parse as Python qualifies unless an
        `or`, `if` or `lambda` stands outside its brackets.
    """
    tree = _premise_tree(part)
    if tree is None:
        return not _top_level_words(mask_strings(part)[0])
    return isinstance(tree, ast.Compare) and all(
        isinstance(op, _RELATION_NODES) for op in tree.ops)


def _parse_assuming_disjunction(part: str):
    """Intent:
        One assuming conjunct whose outermost operator is `or`, as its
        alternatives: a list with one entry per part the `or` joins,
        each the list of links that part's conjuncts read as. A part
        that is itself an `or` (inside brackets) is one link of relation
        `"or"`, its text as `lhs` and its alternatives as `disjuncts`.

    Notes:
        `None` when `part` is not an `or` read as Python, or when any
        part it joins is not a plain relation, a chain of them, or an
        `and` or `or` of these.
    """
    from types import SimpleNamespace
    text = normalize(part.strip())
    masked, literals = mask_strings(text)
    tree = _premise_tree(text)
    if not (isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.Or)):
        return None
    alternatives = []
    for value in tree.values:
        segment = ast.get_source_segment(masked, value)
        if segment is None:
            return None
        links: list = []
        for conjunct in _split_top_and(unmask_strings(segment, literals)):
            read = _parse_assuming_links(conjunct)
            if read is None:
                nested = _parse_assuming_disjunction(conjunct)
                if nested is None:
                    return None
                read = [SimpleNamespace(lhs=normalize(conjunct.strip()),
                                        relation="or", rhs="",
                                        disjuncts=nested)]
            links.extend(read)
        if not links:
            return None
        alternatives.append(links)
    return alternatives


def _disjunction_link(part: str):
    """Intent:
        The link an assuming conjunct joined by `or` reads as:
        relation `"or"`, the normalized text as `lhs`, an empty `rhs`,
        and the alternatives `_parse_assuming_disjunction` gives as
        `disjuncts`. None when it does not read as one.
    """
    from types import SimpleNamespace
    alternatives = _parse_assuming_disjunction(part)
    if alternatives is None:
        return None
    return SimpleNamespace(lhs=normalize(part.strip()), relation="or",
                           rhs="", disjuncts=alternatives)


class UnreadPremise(ValueError):
    """A premise link that does not read as the relation it names."""


def _joined_by_or(part: str) -> bool:
    """Whether the outermost operator of the assuming conjunct `part`
    is `or`, as Python reads it, or, for text that does not parse as
    Python, whether an `or` stands outside its brackets."""
    text = normalize(part.strip())
    tree = _premise_tree(text)
    if tree is None:
        return "or" in _top_level_words(mask_strings(text)[0])
    return isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.Or)


def _or_premise_refusal(cj, part: str) -> "Probe":  # :draft
    """The row for a claim whose assuming clause joins, with `or`, a
    part the premise reader does not read as a plain relation, or
    whose `or` it cannot read as Python reads it."""
    shown = part.strip()
    if _premise_tree(normalize(shown)) is not None:
        why = (f"{shown!r} joins something else, so the premise is not "
               f"read")
    elif "~=" in normalize(shown):
        why = (f"{shown!r} uses `~=`, which is not Python, so its `or` "
               f"is not read; write `abs(a - b) <= ε` for `a ~= b`")
    elif "\n" in shown:
        why = (f"{shown!r} breaks across lines outside brackets, so it "
               f"is not read as one expression; put the clause in "
               f"brackets or on one line")
    else:
        why = (f"{shown!r} does not read as a Python expression, so its "
               f"`or` is not read")
    return Probe(cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
                 "skipped:misspecified", route=None,
                 note=f"an `or` in an assuming clause joins plain relations "
                      f"(==, !=, >=, <=, >, <), chains of them, and `and` "
                      f"or `or` of these; {why}",
                 meta={"mathema.invalid_conjecture": True})


def _premise_no_value_row(cj, statement: str, note: str, part: str,
                          at: str, checked: int,
                          meta: "dict | None" = None) -> "Probe":  # :draft
    """The unknown row for a claim that fails, or cannot be read, at
    `at`, where the premise part `part` has no value: the point is
    neither inside nor outside the premise, so it is undecided."""
    words = (f"the premise part {part} has no value at {at}, where the "
             f"claim fails, so the point is undecided: the premise neither "
             f"admits nor excludes it")
    return Probe(cj.name, statement, "unknown", route="probe",
                 n=max(0, checked), note=f"{note}; {words}".lstrip("; "),
                 meta={**(meta or {}),
                       "mathema.premise_no_value": {"part": part, "at": at}})


def _premise_unvalued_family_row(cj, statement: str, note: str, part: str,
                                 checked) -> "Probe":  # :draft
    """The unknown row for a claim family's trials where the premise
    part `part` had no value at a trial, which was set aside unrun."""
    words = (f"the premise part {part} has no value at a point the "
             f"family's trials drew, so that point is undecided: the "
             f"premise neither admits nor excludes it")
    return Probe(cj.name, statement, "unknown", route="probe",
                 n=checked if isinstance(checked, int) else 0,
                 note=f"{note}; {words}".lstrip("; "),
                 meta={"mathema.premise_no_value": {"part": part}})


def premise_link_holds(lhs: str, relation: str, rhs: str,
                       holds: Callable[[str, str, str], bool]) -> bool:
    """Intent:
        Whether one premise link holds, `holds(lhs, relation, rhs)`
        deciding a plain relation. A link of relation `"or"` holds when
        any of its alternatives holds, an alternative when each of its
        links holds, tried left to right as Python evaluates `or` and
        `and`, so a part after the deciding one is never evaluated.

    Raises:
        UnreadPremise: an `"or"` link whose text does not read as one.
        Anything `holds` raises, unchanged.
    """
    if relation != "or":
        return holds(lhs, relation, rhs)
    alternatives = _disjunction_alternatives(lhs)
    if alternatives is None:
        raise UnreadPremise(f"not a premise joined by or: {lhs!r}")
    return any(all(premise_link_holds(left, rel, right, holds)
                   for left, rel, right in alternative)
               for alternative in alternatives)


#: the premise words with a value at every real argument, or every
#: sequence the claim binds
_TOTAL_PREMISE_WORDS = frozenset({
    "abs", "min", "max", "len", "dim", "exp", "sin", "cos", "atan",
    "sinh", "cosh", "tanh", "floor", "ceil", "round", "sign", "erf",
    "sum", "count", "norm", "transpose", "int", "float"})


def _premise_part_maybe_unvalued(assumption, cj_domain, fn=None,
                                 own_names=frozenset()) -> "str | None":
    """Intent:
        The text of the first premise part that may have no value at
        some point of the domain, None when every part has one at every
        point. A part may lack one where it calls a function other than
        the total premise words, divides by something other than a
        nonzero number, raises to a power other than a whole number, or
        indexes. A call to `f`, or to `fn` by one of `own_names`, is
        total where the body of `fn` raises and asserts nothing and does
        none of those itself. A part is
        cleared where each such term, read as written, has a value over
        the whole domain (`_valued_term_by_term`).
    """
    own: frozenset = frozenset()
    if fn is not None and _body_is_total(fn):
        own = frozenset({"f", *own_names})
    for lhs, relation, rhs in assumption or ():
        for side in (lhs, rhs):
            if side and _maybe_unvalued(str(side), cj_domain, own):
                return f"{lhs} {relation} {rhs}"
    return None


def _partial_nodes(tree, allowed_calls=frozenset()) -> bool:
    """Whether the syntax tree `tree` calls a function other than the
    total premise words and `allowed_calls`, divides by something other
    than a nonzero number, raises to a power other than a whole number,
    or indexes."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name not in _TOTAL_PREMISE_WORDS | allowed_calls:
                return True
        elif isinstance(node, ast.Subscript):
            return True
        elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            right = node.right
            if not (isinstance(right, ast.Constant)
                    and isinstance(right.value, (int, float))
                    and not isinstance(right.value, bool) and right.value != 0):
                return True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            power = node.right
            if not (isinstance(power, ast.Constant)
                    and isinstance(power.value, int)
                    and not isinstance(power.value, bool) and power.value >= 0):
                return True
    return False


def _body_is_total(fn) -> bool:
    """Whether the body of `fn` raises and asserts nothing and has none
    of the parts that may lack a value (`_partial_nodes`)."""
    import inspect
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))))
    except (OSError, TypeError, SyntaxError, ValueError):
        return False
    functions = [n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(functions) != 1:
        return False
    body = functions[0]
    if any(isinstance(n, (ast.Raise, ast.Assert, ast.Try, ast.With,
                          ast.While, ast.For, ast.Lambda))
           for n in ast.walk(body)):
        return False
    return not any(_partial_nodes(stmt) for stmt in body.body)


def _maybe_unvalued(text: str, cj_domain,
                    total_calls: frozenset = frozenset()) -> bool:
    """Whether the premise side `text` may have no value at some point
    of the domain (`_premise_part_maybe_unvalued`), a call to a name in
    `total_calls` read as total."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return True
    if not _partial_nodes(tree, total_calls):
        return False
    return not _valued_term_by_term(tree, cj_domain, total_calls)


def _valued_term_by_term(tree, cj_domain, total_calls: frozenset) -> bool:
    """Intent:
        Whether every term of the premise side `tree` has a value at
        every point of the domain, read as written, term by term: each
        root's argument nonnegative, each logarithm's positive, each
        divisor nonzero, each base of a fractional power nonnegative
        (positive under a negative power), as `_holds_over_the_domain`
        shows. A call to anything else that is not a total premise word
        or in `total_calls`, an index, or a power that is not a number,
        is not shown.
    """
    def number(node):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = number(node.operand)
            return None if inner is None else -inner
        if isinstance(node, ast.Constant) and isinstance(
                node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        return None
    needs: list = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name in _TOTAL_PREMISE_WORDS | total_calls:
                continue
            if name == "sqrt" and len(node.args) == 1:
                needs.append((node.args[0], ">="))
            elif name in ("log", "log10", "log2") and len(node.args) == 1:
                needs.append((node.args[0], ">"))
            else:
                return False
        elif isinstance(node, ast.Subscript):
            return False
        elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if number(node.right) in (None, 0):
                needs.append((node.right, "!="))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            power = number(node.right)
            if power is None:
                return False
            if float(power).is_integer():
                if power < 0:
                    needs.append((node.left, "!="))
            else:
                needs.append((node.left, ">" if power < 0 else ">="))
    return all(_holds_over_the_domain(ast.unparse(term), relation, cj_domain)
               for term, relation in needs)


def _holds_over_the_domain(text: str, relation: str, cj_domain) -> bool:
    """Whether the term `text` is nonnegative (`>=`), positive (`>`) or
    nonzero (`!=`) at every point of the domain, as sympy shows it from
    the signs the domain gives its variables, or, for one variable
    bound to an interval or a finite set, from the term's values over
    it; False whenever that is not shown."""
    try:
        import sympy
        from sympy.calculus.util import function_range

        from .domain import bound_to_sympy_set
        names = sorted({n.id for n in ast.walk(ast.parse(text, mode="eval"))
                        if isinstance(n, ast.Name)} & set(cj_domain or {}))
        symbols = _domain_symbols(names, cj_domain)
        if symbols is None:
            return False
        expr = sympy.sympify(text, locals=dict(symbols))
        if expr.atoms(sympy.core.function.AppliedUndef) or expr.free_symbols \
                - set(symbols.values()):
            return False
        sign = {">=": expr.is_nonnegative, ">": expr.is_positive,
                "!=": expr.is_nonzero}[relation]
        if sign is True:
            return True
        if len(names) != 1:
            return False
        region = bound_to_sympy_set(cj_domain[names[0]])
        symbol = symbols[names[0]]
        if isinstance(region, sympy.FiniteSet):
            values = [expr.subs(symbol, v) for v in region]
        elif isinstance(region, sympy.Interval):
            span = function_range(expr, symbol, region)
            wanted = {">=": sympy.Interval(0, sympy.oo),
                      ">": sympy.Interval.open(0, sympy.oo),
                      "!=": sympy.S.Reals - sympy.FiniteSet(0)}[relation]
            return bool(span.is_subset(wanted))
        else:
            return False
        test = {">=": lambda v: v >= 0, ">": lambda v: v > 0,
                "!=": lambda v: v != 0}[relation]
        return all(v.is_real and bool(test(v)) for v in values)
    except Exception:
        return False


def _domain_symbols(names, cj_domain) -> "dict | None":
    """Real sympy symbols for `names`, each nonnegative or positive where
    its interval's lower end shows it; None when a name is not bound to
    an interval or a finite set of reals."""
    import sympy

    from .domain import bound_to_sympy_set
    symbols = {}
    for name in names:
        try:
            region = bound_to_sympy_set(cj_domain[name])
            low = region.inf
        except Exception:
            return None
        if not (region.is_subset(sympy.S.Reals) and low.is_real):
            return None
        if low > 0 or (low == 0 and not region.contains(0)):
            symbols[name] = sympy.Symbol(name, positive=True)
        elif low >= 0:
            symbols[name] = sympy.Symbol(name, nonnegative=True)
        else:
            symbols[name] = sympy.Symbol(name, real=True)
    return symbols


class PremiseNoValue(Exception):
    """A premise part with no value at the point: `part` is its text."""

    def __init__(self, part: str):
        super().__init__(part)
        self.part = part


class PremiseCannotApply(PremiseNoValue):
    """A premise part whose comparison cannot apply to its values at the
    point (a complex value against a number, text against a number):
    `part` is its text, `why` what its values were."""

    def __init__(self, part: str, why: str = ""):
        super().__init__(part)
        self.why = why


def cannot_apply_words(part: str, at: str, why: str = "") -> str:  # :draft
    """The words for a point where the premise part `part` cannot
    compare its values, naming how to leave the point out: an assuming
    clause that excludes it (the base of a fractional power kept
    nonnegative, where the part has one), or reading the value as
    complex."""
    clause = None
    try:
        for node in ast.walk(ast.parse(_premise_side_text(part),
                                       mode="eval")):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                power = _constant_number(node.right)
                if power is not None and not float(power).is_integer():
                    clause = f"assuming {ast.unparse(node.left)} >= 0"
                    break
    except SyntaxError:
        clause = None
    exclude = (f"add an assuming clause that excludes it ({clause})" if clause
               else f"add an assuming clause that excludes {at}")
    return (f"the premise part {part} cannot compare its values at {at}"
            + (f" ({why})" if why else "")
            + f", so the point is judged by the claim; to leave it out, "
              f"{exclude}, or treat the value as complex")


def _constant_number(node) -> "float | None":
    """The number the syntax tree `node` writes with numbers alone
    (`0.5`, `1/3`, `-(2/3)`), None when it writes anything else."""
    if isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub,
                                                              ast.UAdd)):
        inner = _constant_number(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _constant_number(node.left), _constant_number(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Div):
            return None if right == 0 else left / right
        return {ast.Add: left + right, ast.Sub: left - right,
                ast.Mult: left * right}[type(node.op)]
    return None


def _premise_side_text(part: str) -> str:
    """The text of the premise part `part` with its relation removed,
    both sides joined by `+` so each reads as one expression."""
    for op in ("<=", ">=", "!=", "==", "<", ">"):
        if f" {op} " in part:
            left, right = part.split(f" {op} ", 1)
            return f"({left}) + ({right})"
    return part


def premise_link_value(lhs: str, relation: str, rhs: str,
                       holds: Callable[[str, str, str], bool]) -> bool:
    """Intent:
        Whether one premise link holds, read three ways where a part has
        no value: `holds(lhs, relation, rhs)` decides a plain relation,
        or raises `PremiseNoValue` where its part has none. A link of
        relation `"or"` is true where any alternative is true, false
        where every alternative is false; an alternative is false where
        any of its links is false, true where every link is true. A part
        with no value decides nothing, so the order of the parts never
        changes the answer.

    Raises:
        PremiseNoValue: the link has no value at the point; `part` names
            the first part read that had none.
        UnreadPremise: an `"or"` link whose text does not read as one.
    """
    if relation != "or":
        return holds(lhs, relation, rhs)
    alternatives = _disjunction_alternatives(lhs)
    if alternatives is None:
        raise UnreadPremise(f"not a premise joined by or: {lhs!r}")
    return premise_links_value(
        [lambda alternative=alternative: premise_links_value(
            [lambda link=link: premise_link_value(link[0], link[1], link[2],
                                                  holds)
             for link in alternative], conjunction=True)
         for alternative in alternatives], conjunction=False)


def premise_links_value(parts, conjunction: bool) -> bool:
    """Intent:
        The three-valued `and` (`conjunction`) or `or` of `parts`, each a
        callable giving True or False or raising `PremiseNoValue`, read
        in turn until one decides. A conjunction is False where any part
        is False, an alternation True where any part is True; otherwise
        a part with no value leaves the whole with none.

    Raises:
        PremiseNoValue: the whole has no value; `part` names the first
            part read that had none, a `PremiseCannotApply` only where
            no part raised.
    """
    unvalued = None
    for part in parts:
        try:
            value = bool(part())
        except PremiseNoValue as e:
            # a part with no value outweighs one that cannot compare
            if unvalued is None or (isinstance(unvalued, PremiseCannotApply)
                                    and not isinstance(e, PremiseCannotApply)):
                unvalued = e
            continue
        if value is not conjunction:
            return value
    if unvalued is not None:
        raise unvalued
    return conjunction


@functools.lru_cache(maxsize=1024)
def _disjunction_alternatives(text: str) -> "tuple | None":
    """The alternatives of the premise `text` joined by `or`, each a
    tuple of `(lhs, relation, rhs)` links, read once per text; None
    when it does not read as one (`_parse_assuming_disjunction`)."""
    alternatives = _parse_assuming_disjunction(text)
    if alternatives is None:
        return None
    return tuple(tuple((link.lhs, link.relation, link.rhs)
                       for link in alternative)
                 for alternative in alternatives)


def _interpret_assumption(cj, conjectures):
    """Intent:
        Give a claim's `assuming <...>,` clause its constraining
        semantics. Accepted shapes:
        - a relation, or an `and`-joined conjunction of relations
          (`assuming b^2 - 4*a*c >= 0.01, ...`);
        - `is_defined(f)` / `f is defined`: the exact region where
          every call to f returns, computed fresh and PINNED into the
          statement as `is_defined(f) --> <region>`;
        - a pinned form (`<name> --> <region>`, `is_defined(f) -->
          <region>`): the recorded region, parse-validated here and
          then checked by the caller against a fresh computation. A
          pin that still agrees is kept byte-exact (the record stays
          stable); one the code has moved out from under is recomputed
          with a note. This is what makes a rendered statement
          round-trip without ever asserting a stale region;
        - a bare name referencing a sibling claim whose statement IS a
          relation (`assuming real_roots, ...`), rendered pinned;
        - `<name> is proven` / `<name> holds`: the prerequisite-lemma
          form, the referenced claim, earlier in the same batch, must
          have reached that verdict, and an empirical prerequisite
          caps this claim's own maximum verdict at holds.

    Notes:
        Returns None for no clause; ("relation", display,
        [Conjecture, ...]) for constraint clauses; ("defined",
        display) for the un-pinned is_defined form (the caller
        computes and pins the region); ("verdict", display, name,
        wanted) for the prerequisite form; a Probe (skip) when the
        clause was clearly meant to be interpreted but can't be.
    """
    raw = (cj.assuming or "").strip()
    if not raw:
        return None
    text = re.sub(r"^assuming\s+", "", raw).strip()
    for part in _split_top_and(text):
        gate = re.match(r"^\s*(is_missing_safe|is_absent_safe)\s*\(.*\)\s*$", part)
        if gate is not None:
            note = _gate_premise_refusal(cj)
            return Probe(cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
                         "skipped:misspecified", route=None, note=note)

    # a matrix STRUCTURE premise (`assuming A is symmetric`,
    # `assuming is_positive_definite(A)`): a conjunct naming a matrix
    # predicate over a bare parameter. It narrows synthesis to
    # matrices with the structure (entailment-closed) and, on the
    # derive route, becomes a sympy assumption. A clause of structure
    # conjuncts alone is a structure premise; one that also states
    # relations (`assuming A is symmetric and det(A) > 0`) is a
    # relation premise over the rest, carrying the structures too.
    from . import matrices as _mtx
    from .grammar import parse_domain_safety
    struct_map: dict = {}
    others: list = []
    for part in _split_top_and(text):
        parsed = parse_domain_safety(part.strip())
        if (parsed is not None and not parsed[0].startswith("not ")
                and parsed[0] in _mtx.PROPERTIES
                and parsed[1].isidentifier()):
            struct_map.setdefault(parsed[1], set()).add(parsed[0])
        else:
            others.append(part.strip())
    closed = {param: tuple(sorted(_mtx.entailed(props)))
              for param, props in struct_map.items()}
    if struct_map and not others:
        return ("structure", text, closed)

    def skip(reason: str):
        return Probe(cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
                     "skipped", route=None, note=reason)

    def conjuncts_of(region_text: str, display: str):
        parsed_list = []
        for part in _split_top_and(region_text):
            parsed = _parse_assuming_links(part)
            if parsed is None:
                joined = _disjunction_link(part)
                if joined is not None:
                    parsed = [joined]
                elif _joined_by_or(part):
                    return _or_premise_refusal(cj, part)
            inner = part.strip()[1:-1].strip()
            if (parsed is None and part.strip().startswith("(")
                    and part.strip().endswith(")")
                    and len(_split_top_and(inner)) > 1):
                return skip(f"a parenthesised conjunction in an assuming "
                            f"clause is not supported yet: write it without "
                            f"the parentheses, `assuming {inner}`")
            if parsed is None:
                return skip(f"assuming clause must be a plain relation "
                            f"(==, !=, >=, <=, >, <), or a chain of "
                            f"ordering relations (a < 0 < b): {part!r}")
            parsed_list.extend(parsed)
        if not parsed_list:
            return skip(f"empty assuming region in {text!r}")
        return ("relation", display, parsed_list)

    defined_form = re.fullmatch(
        r"(?:is_defined\(\s*f\s*\)|f\s+is\s+defined)"
        r"(?:\s*(?:-->|=>|⟹)\s*(?P<region>.+))?", text, re.DOTALL)
    if defined_form is not None:
        region = defined_form.group("region")
        if region is None:
            return ("defined", "f is defined")
        # the pinned form: the region after --> is the record's own
        # resolved fact. Parse-validated here (a garbage pin skips
        # loudly), then handed back as text: the caller recomputes the
        # region from the live code and keeps the pin only while the
        # two still agree, so a record can never keep asserting a
        # region the code has moved out from under.
        parsed = conjuncts_of(region.strip(),
                              f"f is defined --> {region.strip()}")
        if isinstance(parsed, Probe):
            return parsed
        return ("defined-pinned", f"f is defined --> {region.strip()}",
                region.strip())
    # one or more `<name> holds` / `<name> is proven` conjuncts: a
    # claim may rest on several lemmas, and the weakest of them bounds
    # what this claim can reach
    parts = [part.strip() for part in _split_top_and(text)]
    verdicts = [_ASSUMING_VERDICT.match(part) for part in parts]
    if any(v is not None for v in verdicts):
        if not all(v is not None for v in verdicts):
            unmatched = [part for part, v in zip(parts, verdicts) if v is None]
            return skip(f"assuming mixes lemma references with other "
                        f"conditions ({', '.join(repr(u) for u in unmatched)}) "
                        f"; state the lemmas in one `assuming` clause and "
                        f"the region conditions in the claim's own domain")
        refs = [(v.group(1), "proven" if " is " in part else "holds")
                for v, part in zip(verdicts, parts)]
        # a discharged lemma is an established fact, so its statement
        # is available to the proof as well as its verdict, the
        # caller decides whether the regions line up (see
        # _lemma_conjuncts)
        lemmas = [c for c in conjectures
                  if c is not cj and getattr(c, "name", None)
                  in {name for name, _ in refs}]
        return ("verdict", text, refs, lemmas)
    other_verdict = re.search(
        r"(?:^|\band\s+)([A-Za-z_]\w*(?:\.\w+)*)\s+is\s+"
        r"(falsified|unknown)\b", text)
    if other_verdict is not None:
        # a premise rests on a claim that holds or is proven; any other
        # verdict word is refused rather than read as no premise at all
        ref, word = other_verdict.group(1), other_verdict.group(2)
        names = {getattr(c, "name", None) for c in conjectures
                 if c is not cj}
        missing = ("" if ref in names else
                   f"; and {ref!r} names no claim in this batch")
        return skip(f"`assuming {ref} is {word}` is not a premise mathema "
                    f"reads: a premise rests on a claim that holds or is "
                    f"proven (`assuming {ref} holds`, `assuming {ref} is "
                    f"proven`){missing}")
    pinned_name = re.fullmatch(r"([A-Za-z_]\w*(?:\.\w+)*)\s*(?:-->|=>|⟹)\s*(.+)",
                               text, re.DOTALL)
    if pinned_name is not None:
        name, region = pinned_name.group(1), pinned_name.group(2).strip()
        return conjuncts_of(region, f"{name} --> {region}")
    if re.fullmatch(r"[A-Za-z_]\w*", text):
        ref = next((c for c in conjectures
                    if c is not cj and getattr(c, "name", None) == text), None)
        if ref is None or not ref.rhs or ref.relation not in _ASSUMING_RELATIONS:
            return skip(f"assuming references {text!r}, which is not a "
                        f"claim in this batch with a plain relation statement")
        region = f"{ref.lhs} {ref.relation} {ref.rhs}"
        return conjuncts_of(region, f"{ref.name} --> {region}")
    if struct_map:
        relations = conjuncts_of(" and ".join(
            f"({o})" if _joined_by_or(o) else o for o in others), text)
        if isinstance(relations, Probe):
            return relations
        return (*relations, closed)
    return conjuncts_of(text, text)


#: how to write each math constant when a parameter of the same name
#: takes the bare token
_CONSTANT_SPELLINGS = {
    "e": "write exp(1) for Euler's number",
    "pi": "write acos(-1) for pi",
    "oo": "write inf for infinity",
    "inf": "write oo for infinity",
    "infinity": "write inf for infinity",
}


def _shadowed_constants(lhs: str, rhs: str, param_names: set) -> list[str]:
    """Intent:
        Math-constant names (`e`/`pi`) that a real parameter shadows: a
        bare `ast.Name` in the law that is both a `MATH_CONSTANTS` name
        AND a parameter. The parameter wins (unchanged), but the caller
        warns, naming the spelling that still reaches the constant
        (`_CONSTANT_SPELLINGS`), so the reading is never silent.

    Notes:
        Value position only: a name in a call's function slot (there is
        none for these, but the guard keeps the rule exact) is not a
        shadow. `None` sides contribute nothing.
    """
    hits: list[str] = []
    for src in (lhs, rhs):
        if not src:
            continue
        try:
            tree = ast.parse(str(src), mode="eval")
        except SyntaxError:
            continue
        call_func_ids = {id(n.func) for n in ast.walk(tree)
                         if isinstance(n, ast.Call)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and id(node) not in call_func_ids \
                    and node.id in MATH_CONSTANTS and node.id in param_names \
                    and node.id not in hits:
                hits.append(node.id)
    return hits


#: names a claim may use as values without declaring them: the
#: mathematical constants, infinity, the missing-value sentinel, and the
#: claim's own tolerance
_KNOWN_VALUE_NAMES = frozenset(
    set(MATH_CONSTANTS) | {"oo", "infinity", "inf", "nan", "missing",
                           "eps", "epsilon", "ε", _D_AT_SENTINEL})

#: calls whose argument after the expression is a variable they bind
#: (`d(f(x), x)`, `Sum(f(i), i, 1, n)`, `lim(f(x), x, 0)`)
_BINDING_CALLS = frozenset({"d", "integrate", "Sum", "Prod", "sum", "prod",
                            "lim"})


def _bound_by_calls(tree) -> set:
    """Intent:
        The variables a derivative, integral, sum, product or limit
        binds inside a parsed expression: the argument after the
        expression, every differentiation variable of `d`, and each
        variable a `d(...) @ {x = a}` evaluation substitutes.
    """
    bound: set = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _BINDING_CALLS):
            continue
        args = node.args[1:]
        if node.func.id != "d":
            args = args[:1]
        after_at = None
        for arg in args:
            if isinstance(arg, ast.Name) and arg.id == _D_AT_SENTINEL:
                after_at = 0
                continue
            if after_at is not None:
                if after_at % 2 == 0 and isinstance(arg, ast.Name):
                    bound.add(arg.id)
                after_at += 1
            elif isinstance(arg, ast.Name):
                bound.add(arg.id)
    return bound


def _sides(lv, rv) -> str:
    """Intent:
        The two compared values of a failed relation, `left vs right`;
        two strings that differ yet read the same (a composed and a
        decomposed character) are both spelled out.
    """
    if isinstance(lv, str) and isinstance(rv, str):
        import unicodedata

        from .probing import spell_text
        alike = lv != rv and (unicodedata.normalize("NFC", lv)
                              == unicodedata.normalize("NFC", rv))
        return f"{spell_text(lv, force=alike)} vs {spell_text(rv, force=alike)}"
    return f"{lv!r} vs {rv!r}"


def _names_in_claim(cj) -> set:
    """Intent:
        Every bare name the claim's statement reads, across its sides
        and chain links: the parameters it quantifies. A parameter the
        claim fills with a literal (`f(values, "nope")`) is not among
        them.
    """
    names: set = set()
    sides = [cj.lhs, cj.rhs] + [t for link in (cj.links or ()) for t in (link[0], link[2])]
    for side in sides:
        if not side:
            continue
        try:
            tree = ast.parse(side, mode="eval")
        except SyntaxError:
            continue
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return names


def _declared_names(cj, cj_domain: dict, facts, fn) -> set:
    """Intent:
        Every name a claim may use as a value: the function's
        parameters, names bound by `for`/`let`, bound functions, the
        dimension names of a declared space (`R^(m,n)`) or of a `Shape`
        marker on the signature, and the known constants.
    """
    declared = (set(facts.params) | set(cj_domain) | set(cj.free_vars)
                | set(cj.funcs or ()) | set(_KNOWN_VALUE_NAMES) | {"f"})
    for bound in cj_domain.values():
        declared |= {d for d in getattr(bound, "dims", ()) if isinstance(d, str)}
    if fn is not None:
        try:
            from .types import shapes_from_signature
            for marker in shapes_from_signature(fn).values():
                declared |= {d for d in getattr(marker, "dims", ())
                             if isinstance(d, str)}
        except Exception:
            pass
    return declared


def _premise_part_sides(part: str) -> "list | None":
    """The side texts of the assuming conjunct `part`: those of its
    plain relations, and for a conjunct joined by `or` those of every
    link of every alternative; None when it reads as neither."""
    links = _parse_assuming_links(part)
    if links is not None:
        return [side for link in links for side in (link.lhs, link.rhs)]
    if not _joined_by_or(part):
        return None
    alternatives = _disjunction_alternatives(normalize(part.strip()))
    if alternatives is None:
        return None
    sides: list = []
    for alternative in alternatives:
        for lhs, relation, rhs in alternative:
            if relation == "or":
                inner = _premise_part_sides(lhs)
                if inner is None:
                    return None
                sides += inner
            else:
                sides += [lhs, rhs]
    return sides


def _undeclared_names(cj, declared: set) -> list[str]:
    """Intent:
        The names a claim's statement, chain links and relational
        premise, its `or` alternatives included, use as values that
        nothing declares, in the order they first appear. A name used as a subscript (`f(n)[i]`) is an
        index, quantified over the valid positions, and so is bound. Empty for a claim whose statement is not a
        relation (a safety predicate, `f =:= g`), whose operands are
        read differently.
    """
    if cj.relation not in ("==", "~=", "!=", "<=", ">=", "<", ">", "raises",
                           "in", "not in"):
        return []
    sides = [cj.lhs] if cj.relation == "raises" or cj.rhs_bound is not None \
        else [cj.lhs, cj.rhs]
    for link in cj.links or ():
        sides += [link[0], link[2]]
    premise = re.sub(r"^assuming\s+", "", (cj.assuming or "").strip())
    if premise and "-->" not in premise:
        parts = [_premise_part_sides(p) for p in _split_top_and(premise)]
        if all(p is not None for p in parts):
            sides += [side for part in parts for side in part]
    trees = []
    for src in sides:
        if not src:
            continue
        try:
            trees.append(ast.parse(str(src), mode="eval"))
        except SyntaxError:
            continue
    # a subscript index (`f(n)[i] == i`) binds its name on every side
    indices = {n.id for tree in trees for sub in ast.walk(tree)
               if isinstance(sub, ast.Subscript)
               for n in ast.walk(sub.slice) if isinstance(n, ast.Name)}
    found: list[str] = []
    for tree in trees:
        call_funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        bound = _bound_by_calls(tree) | indices
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and id(node) not in call_funcs
                    and not node.id.startswith("__")
                    and node.id not in declared and node.id not in bound
                    and node.id not in found):
                found.append(node.id)
    return found


def _unbound_call_names(lhs: str, rhs: str, existing: set) -> list[str]:
    """Intent:
        Call-position names in a claim's law text that aren't `f`, a
        recognized math/reserved call form, or already bound, the
        candidates for scope resolution, and the names the renderer
        must treat as functions in the meantime.
    """
    from .grammar import reserved_names
    known = ({"f"} | existing | set(_SAFE_FUNCS) | reserved_names()
             | {"sum", "prod", "raises"} | set(linalg.VOCABULARY))
    found: list[str] = []
    for src in (lhs, rhs):
        if not src:
            continue
        try:
            tree = ast.parse(str(src), mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and not node.func.id.startswith("__") \
                    and node.func.id not in known and node.func.id not in found:
                found.append(node.func.id)
    return found


def _collect_definedness_guards(fn, facts) -> list:
    """Every raise-region guard of fn itself; see `_definedness_guards`."""
    return _definedness_guards(fn, facts)[0]


def _definedness_guards(fn, facts, working: bool = False,
                        domain: "dict | None" = None) -> "tuple[list, list]":
    """Intent:
        `(guards, gaps)`: every raise-region guard of fn itself,
        registered partiality lemmas plus explicit raise branches from
        the piecewise lift, and the reasons the list may be incomplete
        (a statement the walk stopped at, an operation whose region does
        not lift, a call whose definedness is not known, explicit raises
        the piecewise lift could not read). An explicit raise counts
        whatever its exception type, `raise OverflowError` included,
        since it is the author defining the function (P2). With
        `working`, the explicit raises are the function's own guards
        cutting its working domain (decision A) and are left out; what
        remains is every way a call inside the working domain fails.
    """
    from .symbolic._conditioned import lift_piecewise
    from .symbolic._partiality import partiality_walk
    guards: list = []
    gaps: list = []
    opaque: list = []
    try:
        walked, unread = partiality_walk(fn, facts, domain, opaque_out=opaque)
        guards += walked
        if unread:
            gaps.append(unread)
    except Exception:
        gaps.append("the raise-region pass failed")
    gaps += opaque
    raises = facts.tree is not None and any(
        isinstance(node, ast.Raise) for node in ast.walk(facts.tree))
    if working:
        raises = False
    elif facts.branch_count and not facts.loops and not facts.recursion:
        try:
            pw = lift_piecewise(fn, facts)
            if pw is not None:
                guards += pw.raise_guards
            elif raises:
                gaps.append(_RAISES_UNREAD)
        except Exception:
            if raises:
                gaps.append(_RAISES_UNREAD)
    if raises and not (facts.branch_count and not facts.loops
                       and not facts.recursion):
        gaps.append("the explicit raises do not lift")
    enforced = getattr(fn, "__mathema_enforced_range__", None)
    if enforced and (enforced.get("intervals") or enforced.get("checks")):
        region = _range_violation_region(fn, facts, enforced)
        if region is None:
            gaps.append("derive cannot read the result range enforce_range "
                        "checks, so it decides nothing about it; the probe "
                        "runs the code instead")
        else:
            guards.append((region, "RangeError"))
    return guards, gaps


# claims never judged over the working domain: `raises` and
# `excluded_outside_domain` ask about the inputs the guards refuse, over
# the whole domain, and the state and repeatability families are read
# from the source without calling f
_WHOLE_DOMAIN_RELATIONS = frozenset(
    ("raises", "excluded_outside_domain", "is_repeatable")
    + tuple(families.GROUPS["stateless"]))


def _working_domain_record(fn, facts, cj, domain: dict) -> dict:
    """Intent:
        What a family claim's working domain is, for the record: each
        parameter whose domain the function's own guards narrow, mapped
        to the narrowed domain as text, and `guards` listing the
        conditions a conditional raise cuts. Empty for a value claim
        (its explicit domain is never narrowed), where no guard
        narrows anything, and for a claim never judged over the working
        domain (`_WHOLE_DOMAIN_RELATIONS`).
    """
    import sympy

    from .domain import bound_to_sympy_set
    if facts is None or cj.relation in _WHOLE_DOMAIN_RELATIONS:
        return {}
    enforced_texts = _enforced_working_texts(fn, facts, cj, domain)
    if cj.relation not in routes.examine_predicates():
        # a value claim: only a parameter it binds no domain for
        if not _reads_working_domain(fn, facts, cj, domain):
            return enforced_texts
        unbound = {p: found[1] for p in facts.params
                   if domain.get(p) is None
                   and (found := _unbound_working_bound(fn, facts, p))}
        cuts = guard_cut_texts(fn, facts) or [
            str(c) for c in _own_guard_conditions(fn, facts)]
        cuts += _finite_guard_texts(facts, domain)
        unbound = {**enforced_texts, **unbound}
        if cuts:
            unbound["guards"] = cuts
        return unbound
    if cj.relation == "is_defined":
        from .claim_families import _claim_bound, _is_defined_working
        if not _is_defined_working(fn, facts,
                                   set(cj.domain or {})
                                   | _claim_bound(fn, domain), domain):
            # the claim binds the domain a guard reads: no working domain
            return {}
    cuts = guard_cut_texts(fn, facts)
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    listed_texts = _finite_guard_texts(facts, domain)
    if not cuts and not enforced and not listed_texts:
        return {}
    out: dict = {}
    from .domain import render_domain_bound as _render_bound
    from .hazards import finite_guard_sets
    for p, values in finite_guard_sets(facts).items():
        if domain.get(p) is None:
            out[p] = _render_bound(values)
    read = _names_in_claim(cj)
    if (cj.lhs or "").strip() == "f" and "f" not in facts.params:
        # a predicate on f itself (`is_defined(f)`) reads every parameter
        read |= set(facts.params)
    for p in facts.params:
        bound = domain.get(p)
        if bound is None:
            if p in read and p not in out \
                    and (found := _unbound_working_bound(fn, facts, p)):
                out[p] = found[1]
            continue
        try:
            here = bound_to_sympy_set(bound)
        except Exception:
            continue
        narrowed = here
        sym = sympy.Symbol(p, real=True)
        if p in enforced:
            try:
                narrowed = narrowed & bound_to_sympy_set(enforced[p])
            except Exception:
                pass
        for text in cuts:
            try:
                cond = sympy.sympify(text, locals={p: sym})
            except Exception:
                continue
            if getattr(cond, "free_symbols", None) != {sym}:
                continue
            try:
                narrowed = narrowed - cond.as_set()
            except Exception:
                continue
        if narrowed != here:
            out[p] = _set_text(narrowed)
    for p, text in enforced_texts.items():
        out.setdefault(p, text)
    if out and (cuts or listed_texts):
        out["guards"] = list(cuts) + listed_texts
    return out


def _enforced_working_texts(fn, facts, cj, domain: dict) -> dict:
    """Intent:
        The working domain of each parameter `@enforce_domain` guards
        that the claim reads and binds no domain for, as text: the
        enforced domain, cut by f's own conditional raises where they
        read that parameter too. Empty when the call binds a domain of
        its own for the parameter.
    """
    from .domain import render_domain_bound
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    if not enforced:
        return {}
    read = _names_in_claim(cj)
    if cj.relation in routes.examine_predicates() \
            and (cj.lhs or "").strip() == "f" and "f" not in facts.params:
        read |= set(facts.params)
    out: dict = {}
    for p, bound in enforced.items():
        if p not in read or p in (cj.domain or {}) \
                or domain.get(p) is not bound:
            continue
        found = _unbound_working_bound(fn, facts, p)
        out[p] = found[1] if found else render_domain_bound(bound)
    return out


def _finite_guard_texts(facts, domain: dict) -> list:
    """The condition of each guard refusing a parameter outside a set of
    strings, as claim text (`side not in {"buy", "sell"}`), for the
    parameters the claim binds no domain for."""
    from .domain import render_domain_bound
    from .hazards import finite_guard_sets
    return [f"{p} not in {render_domain_bound(values)}"
            for p, values in finite_guard_sets(facts).items()
            if (domain or {}).get(p) is None]


def _always_raises(stmts) -> bool:
    """Whether a block of statements raises on every path through it: a
    `raise`, or an `if` whose branches both always raise, reached before
    anything else ends the block."""
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            return True
        if isinstance(stmt, ast.If) and stmt.orelse \
                and _always_raises(stmt.body) and _always_raises(stmt.orelse):
            return True
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
    return False


def _working_domain_empty(fn, facts, cj, domain: dict) -> bool:
    """Intent:
        Whether a claim's working domain is empty: f's own guards
        refuse every input its annotations and binding admit. The
        stateless families (is_state_safe, is_deterministic,
        is_reproducible) are examined from the source alone and are
        never read over a domain. A value claim is read over the
        working domain only for the parameters it binds no domain for,
        so only those parameters can empty it; a raise inside a domain
        it states is a counterexample instead. Read from
        the body (no `return` anywhere and every path ends in a `raise`,
        or the region the admitted domains, `enforce_domain` and every
        raise condition leave, over all parameters at once, shown to
        hold no point) and corroborated by calls at points of the
        domain, each of which must be refused by f's own guard. A
        region whose emptiness is not shown is not empty.
    """
    import inspect

    from ._guard_region import region_is_empty
    from .domain import without_sentinels
    if facts is None or facts.tree is None or not facts.params:
        return False
    value_claim = cj.relation not in routes.examine_predicates()
    if value_claim and not _reads_working_domain(fn, facts, cj, domain):
        return False
    if cj.relation in families.GROUPS["stateless"]:
        # state and repeatability are read from the source, never by
        # calling f, and say nothing about which inputs f accepts
        return False
    empty = _body_always_raises(facts) or region_is_empty(
        _working_region(fn, facts, cj, domain, value_claim))
    if not empty:
        return False
    # the numbers each parameter admits, its holes and absence aside
    domain = {p: without_sentinels(b) if b is not None else None
              for p, b in domain.items()}
    # corroborated: f's own guard refuses a call at each point tried
    from .claim_families import _interval_ends
    points = []
    for value_at in (lambda lo, hi: lo, lambda lo, hi: (lo + hi) / 2,
                     lambda lo, hi: hi):
        point = {}
        for p in facts.params:
            if facts.param_kinds.get(p) not in ("scalar", "int"):
                return False
            ends = _interval_ends(domain.get(p)) or (-1.0, 1.0)
            v = value_at(*ends)
            point[p] = int(v) if facts.param_kinds.get(p) == "int" else float(v)
        points.append(point)
    body = inspect.unwrap(fn)
    for point in points:
        try:
            _call_by_name(fn, point)
        except Exception as exc:
            if not deliberate_raise(exc, body if exc.__class__.__name__
                                    not in ("DomainError",) else fn):
                return False
            continue
        return False
    return True


def _working_region(fn, facts, cj, domain: dict, value_claim: bool):
    """Intent:
        The working domain as one sympy boolean over the real
        parameters: each parameter's admitted interval (the claim's or
        the call's binding, cut to what `@enforce_domain` admits), and
        outside every one of f's own raise conditions. A value claim
        reads only the parameters it binds no domain for. A domain that
        has no reading as a real set contributes no constraint, so the
        region only ever admits more points than the working domain.
    """
    import sympy

    from .domain import bound_to_sympy_set, without_sentinels
    conds = _own_guard_conditions(fn, facts)
    symbol_of = {str(sym): sym for cond in conds
                 for sym in getattr(cond, "free_symbols", ())}
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    bound = _bound_by_claim(fn, cj, domain) if value_claim else set()
    box = []
    for p in facts.params:
        if p in bound:
            continue
        sym = symbol_of.get(p) or sympy.Symbol(p, real=True)
        here = domain.get(p)
        for b in ((here,) if here is not None and here is not enforced.get(p)
                  else ()) + ((enforced[p],) if p in enforced else ()):
            try:
                # the numbers the bound admits, its holes and absence aside
                box.append(bound_to_sympy_set(without_sentinels(b))
                           .as_relational(sym))
            except Exception:
                continue
    return sympy.And(*box, sympy.Not(sympy.Or(*conds)))


def _point_of(text: "str | None") -> dict:
    """The `name = number` pairs a witness text states, before any
    colon that explains it."""
    out: dict = {}
    for name, value in re.findall(
            r"\b([A-Za-z_]\w*) = (-?[0-9.]+(?:e[-+]?\d+)?)\b",
            (text or "").split(":")[0]):
        out[name] = value
    return out


def _stated_point(text: "str | None") -> dict:  # :draft
    """Intent:
        `{name: number}` for the `name = number` and `name = p/q` pairs a
        witness text states before any colon, each as a float.
    """
    out: dict = {}
    for name, top, bottom in re.findall(
            r"\b([A-Za-z_]\w*) = (-?[0-9.]+(?:e[-+]?\d+)?)(?:/([0-9]+))?(?![\w./])",
            (text or "").split(":")[0]):
        try:
            out[name] = float(top) / float(bottom) if bottom else float(top)
        except (ValueError, ZeroDivisionError):
            continue
    return out


def _refused_by_own_guard(fn, witness) -> bool:
    """Whether f, called at a witness point (`{name: value}`), raises
    from one of its own guards."""
    if not witness:
        return False
    try:
        point = {str(k): float(v) for k, v in dict(witness).items()}
    except (TypeError, ValueError):
        return False
    try:
        _call_by_name(fn, point)
    except Exception as exc:
        return deliberate_raise(exc, fn)
    return False


def _own_guard_conditions(fn, facts) -> list:
    """Intent:
        The conditions of f's own explicit raise branches, as sympy
        relations; empty when they do not lift.
    """
    from .symbolic._conditioned import lift_piecewise
    if facts is None or facts.tree is None or not facts.branch_count \
            or facts.loops or facts.recursion:
        return []
    try:
        pw = lift_piecewise(fn, facts)
    except Exception:
        return []
    return [cond for cond, _exc in (getattr(pw, "raise_guards", None) or [])]


def _reads_working_domain(fn, facts, cj, domain: "dict | None") -> bool:
    """Intent:
        Whether a value claim is read over the working domain f's own
        raise branches leave: it binds no domain (in the claim or the
        call) for any parameter those branches read. A raise branch
        true at every input, and a body that raises before any return,
        read every parameter. The domain `@enforce_domain` states is f's
        own guard, not a binding.
    """
    import sympy

    from .hazards import finite_guard_sets
    if cj.relation in routes.examine_predicates() or cj.relation == "raises":
        return False
    conds = _own_guard_conditions(fn, facts)
    read = {str(sym) for cond in conds
            for sym in getattr(cond, "free_symbols", ())}
    read |= set(finite_guard_sets(facts))
    if any(cond is sympy.true for cond in conds) \
            or _body_always_raises(facts):
        # a guard raising on every input, or a body that raises before
        # any return, refuses whatever each parameter is
        read |= set(facts.params)
    return bool(read) and not (read & _bound_by_claim(fn, cj, domain))


def _bound_by_claim(fn, cj, domain: "dict | None") -> set:
    """Intent:
        The parameters a claim or its call binds a domain for. A
        parameter whose domain is the one `@enforce_domain` states is
        not bound by the claim: that domain is one of f's own guards.
    """
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    return set(cj.domain or {}) | {
        p for p, b in (domain or {}).items()
        if p not in enforced or b is not enforced[p]}


def _body_always_raises(facts) -> bool:
    """Whether f's own body holds no `return` and every path through it
    ends in a `raise`: f refuses every input."""
    func = next((n for n in ast.walk(facts.tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None) if facts is not None and facts.tree is not None else None
    if func is None:
        return False
    returns = any(isinstance(n, ast.Return) for n in ast.walk(func))
    return not returns and _always_raises(func.body)


def _unbound_working_bound(fn, facts, p: str):
    """Intent:
        The working domain of a real parameter no binding names, as
        `(Interval, text)`: the real line cut by f's own guards (a
        conditional raise, `@enforce_domain`). None when the guards
        leave the whole line, leave something other than one interval,
        or the parameter is not a real scalar.
    """
    import sympy

    from .domain import Interval, bound_to_sympy_set, render_domain_bound
    from .hazards import finite_guard_sets
    listed = finite_guard_sets(facts).get(p)
    if listed is not None:
        # a guard to a set of strings leaves exactly that set
        return (listed, render_domain_bound(listed))
    if facts.param_kinds.get(p) != "scalar":
        return None
    here = sympy.S.Reals
    enforced = (getattr(fn, "__mathema_enforced_domain__", None) or {}).get(p)
    if enforced is not None:
        try:
            here = here & bound_to_sympy_set(enforced)
        except Exception:
            return None
    sym = sympy.Symbol(p, real=True)
    for text in guard_cut_texts(fn, facts):
        try:
            cond = sympy.sympify(text, locals={p: sym})
        except Exception:
            continue
        if getattr(cond, "free_symbols", None) != {sym}:
            continue
        try:
            here = here - cond.as_set()
        except Exception:
            return None
    if here == sympy.S.Reals:
        return None
    if isinstance(here, sympy.Union) and all(
            isinstance(part, sympy.Interval) for part in here.args):
        # the working domain is a union: stated, while the claim keeps
        # the real line and the routes skip what the guards refuse
        return (None, _set_text(here))
    if not isinstance(here, sympy.Interval):
        return None
    lo = float(here.start) if here.start.is_finite else float("-inf")
    hi = float(here.end) if here.end.is_finite else float("inf")
    return (Interval(lo, hi, not here.left_open, not here.right_open),
            _set_text(here))


def _set_text(found) -> str:
    """A real set as interval text: `[0, 4]`, `(0, 4]`, a union joined
    with `∪`."""
    import sympy
    if isinstance(found, sympy.Interval):
        lo = "(" if found.left_open else "["
        hi = ")" if found.right_open else "]"
        ends = [("-oo" if e == -sympy.oo else "oo" if e == sympy.oo
                 else str(e)) for e in (found.start, found.end)]
        return f"{lo}{ends[0]}, {ends[1]}{hi}"
    if isinstance(found, sympy.Union):
        return " ∪ ".join(_set_text(part) for part in found.args)
    return str(found)


def guard_cut_texts(fn, facts) -> list:
    """Intent:
        Each condition under which fn raises deliberately, as claim
        text (`x < 0`): its own explicit raise branches, the cuts its
        guards make in the working domain. Empty when there are none or
        they do not lift.
    """
    from .symbolic._base import REL_TEXT
    from .symbolic._conditioned import lift_piecewise
    if facts.tree is None or not facts.branch_count or facts.loops \
            or facts.recursion:
        return []
    try:
        pw = lift_piecewise(fn, facts)
    except Exception:
        return []
    import sympy
    out: list = []
    for cond, _exc in (getattr(pw, "raise_guards", None) or []):
        if cond is sympy.true:
            # a guard true at every input is named by its own source
            for text in _constant_guard_sources(fn, facts):
                if text not in out:
                    out.append(text)
            continue
        pieces = list(cond.args) if hasattr(cond, "args") and \
            type(cond).__name__ == "Or" else [cond]
        for piece in pieces:
            op = REL_TEXT.get(type(piece))
            text = (f"{piece.lhs} {op} {piece.rhs}" if op is not None
                    else str(piece))
            if text not in out:
                out.append(text)
    return out


def _constant_guard_sources(fn, facts) -> list:
    """Intent:
        The source text of each `if` test in f's body whose branch
        always raises and whose condition holds at every input (`x < 0
        or x >= 0`, `abs(x) >= 0`): the guard named by its condition as
        written, where its lifted form has collapsed to True.
    """
    import sympy

    from .symbolic._base import _bind_params, _expr_to_sympy
    try:
        params, _aggregate = _bind_params(fn, facts)
    except Exception:
        return []
    out: list = []
    for node in ast.walk(facts.tree):
        if not (isinstance(node, ast.If) and _always_raises(node.body)):
            continue
        try:
            value = _expr_to_sympy(node.test, dict(params))
        except Exception:
            continue
        if isinstance(value, tuple) or getattr(value, "free_symbols", None):
            continue
        if value is sympy.true or (getattr(value, "is_number", False)
                                   and value != 0):
            out.append(ast.unparse(node.test))
    return out


def deliberate_raise(exc: BaseException, fn) -> bool:
    """Intent:
        Whether a call's exception is one of fn's own guards rejecting
        the call (decision A): `@enforce_domain`'s DomainError, an entry
        DimensionError from `@enforce_dimensions`, or a `raise`
        statement in fn's own body. A failed assert, an exit check, a
        RangeError and a raise from anything fn calls are not.
    """
    import inspect

    from .authoring import DimensionError, DomainError, MissingValueError
    if isinstance(exc, MissingValueError):
        return False
    if isinstance(exc, DomainError):
        return True
    if isinstance(exc, DimensionError):
        return not exc.at_exit
    if isinstance(exc, AssertionError):
        return False
    body = inspect.unwrap(fn)
    code = getattr(body, "__code__", None)
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is None or code is None or tb.tb_frame.f_code is not code:
        return False
    return tb.tb_lineno in _raise_lines(body)


def _raise_lines(fn) -> frozenset:
    """The source lines of the `raise` statements in fn's own body; none
    for a callable standing for a function another frontend read
    (`analysis.foreign_body`), whose Python source is a wrapper's."""
    from .analysis import foreign_body
    if foreign_body(fn):
        return frozenset()
    try:
        lines, start = inspect.getsourcelines(fn)
        import textwrap
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    return frozenset(node.lineno + start - 1 for node in ast.walk(tree)
                     if isinstance(node, ast.Raise))


def _range_violation_region(fn, facts, enforced: dict):
    """Intent:
        Where `enforce_range` raises: the lifted result outside one of
        the intervals or checks it enforces, as a sympy condition over
        the parameters, or None when the body does not lift.
    """
    import sympy

    from .symbolic import lift
    try:
        lifted = lift(fn, facts)
    except Exception:
        return None
    if lifted is None or isinstance(lifted.expr, tuple):
        return None
    out = lifted.expr
    parts = []
    for bound in enforced.get("intervals") or ():
        lo, hi = bound[0], bound[1]
        if lo != -math.inf:
            parts.append(out < lo if getattr(bound, "closed_lo", True)
                         else out <= lo)
        if hi != math.inf:
            parts.append(out > hi if getattr(bound, "closed_hi", True)
                         else out >= hi)
    negated = {"<": ">=", "<=": ">", ">": "<=", ">=": "<"}
    for rel, number in enforced.get("checks") or ():
        parts.append(sympy.Rel(out, number, negated[rel]))
    return sympy.Or(*parts) if parts else None


def _negated_guard_texts(cond, negate, op_text) -> list[str]:
    """One guard condition, negated and rendered as claim-grammar
    relation texts. An Or-guard De Morgans into several conjuncts
    (`(a > 1) | (a < 0)` negates to `a <= 1` and `a >= 0`); a
    trivially-false guard contributes nothing; a shape with no plain
    negation contributes nothing either, the guard still gates
    claims through the raise-region machinery, this pass just gains no
    expressible region text from it (under-reporting is conservative:
    a pin with fewer conjuncts assumes less)."""
    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    try:
        cond = _with_timeout(lambda: sympy.simplify(cond),
                             FAST_TIMEOUT_SECONDS)
    except Exception:
        pass
    if cond is sympy.false:
        return []
    if isinstance(cond, sympy.Or):
        out: list[str] = []
        for part in cond.args:
            texts = _negated_guard_texts(part, negate, op_text)
            if not texts:
                return []   # one inexpressible disjunct spoils the negation
            out.extend(texts)
        return out
    flip = negate.get(type(cond))
    if flip is None:
        return []
    flipped = flip(cond.lhs, cond.rhs)
    return [f"{flipped.lhs} {op_text[type(flipped)]} {flipped.rhs}"]


def _definedness_region_structured(fn, facts,
                                   gaps: "list | None" = None,
                                   working: bool = False,
                                   domain: "dict | None" = None) -> list:
    """Intent:
        The region where fn itself returns, as sympy relationals over
        fn's OWN parameter symbols; one per raise guard, negated,
        with And-shaped path guards reduced against the other
        conjuncts. The single structural source: the rendered region
        (`_definedness_region`) and the is_defined family's
        equivalence check both read from here, so they can never
        disagree about what the region is.

    Notes:
        When `gaps` is a list, the reasons the returned conjuncts may
        not be the whole region are appended to it: the guard
        collection's own gaps, and each guard whose negation is not a
        conjunction of relations (`x` a non-positive integer, a divisor
        that is zero everywhere). With `working`, the region is the part
        of the working domain where fn returns: its own explicit raises
        are guards and are left out (`_definedness_guards`). `domain`,
        when given, says which parameters are integers.
    """
    import sympy

    from .symbolic._base import NEGATED_REL as negate
    negated_rels: list = []

    def emit(rel) -> None:
        if rel not in negated_rels:
            negated_rels.append(rel)

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    guards, collection_gaps = _definedness_guards(fn, facts, working, domain)
    dropped: list = []

    def drop(cond) -> None:
        dropped.append(f"the region where {cond} has no expressible "
                       f"complement")
    deferred: list = []
    for cond, _exc in guards:
        if any(isinstance(sym, sympy.Dummy) for sym in cond.free_symbols):
            # a loop body's guard over its trip index: the region is
            # where SOME trip meets it, which no conjunct states
            drop(cond)
            continue
        if isinstance(cond, sympy.Not):
            # a failed assert's region, `not (0 <= x <= 4)`, read as the
            # disjunction it is
            cond = cond.to_nnf()
        # note: simple (and Or-shaped) guards yield conjuncts directly;
        # And-shaped path guards wait for the second pass below (an
        # unsatisfiable one, Eq(x, 0) & (x > 0), simplifies away
        # here first)
        if isinstance(cond, sympy.And):
            try:
                cond = _with_timeout(lambda c=cond: sympy.simplify(c),
                                     FAST_TIMEOUT_SECONDS)
            except Exception:
                pass
            if cond is sympy.false:
                continue
            if isinstance(cond, sympy.And):
                deferred.append(cond)
                continue
        if cond is sympy.false:
            continue
        for piece in ([cond] if not isinstance(cond, sympy.Or)
                      else list(cond.args)):
            flip = negate.get(type(piece))
            if flip is not None and piece is not sympy.false:
                emit(flip(piece.lhs, piece.rhs))
            elif piece is not sympy.false:
                drop(piece)
    for cond in deferred:
        # a path guard And(a1, ..., an) negates to a disjunction, not
        # a region conjunct on its own. But wherever every arg except
        # one is IMPLIED by an existing conjunct (the path condition is
        # the negation of another guard's region, the common
        # guarded-parameter shape), the guard reduces to the negation
        # of the remaining arg, soundly: within the region, a1..ak hold,
        # so not(a1 & ... & an) is exactly not(a_rest).
        rest = [arg for arg in cond.args
                if not any(arg == negated for negated in negated_rels)]
        flip = negate.get(type(rest[0])) if len(rest) == 1 else None
        if flip is not None:
            emit(flip(rest[0].lhs, rest[0].rhs))
        else:
            drop(cond)
    if gaps is not None:
        gaps.extend(collection_gaps + dropped)
    return negated_rels


def _definedness_region(fn, facts) -> list[str]:
    """Intent:
        The structural region rendered as claim-grammar relation texts,
        the `is_defined` suggestion's statements, and the raw
        material `_defined_expansion` substitutes per call.
    """
    from .symbolic._base import REL_TEXT as op_text
    return [f"{rel.lhs} {op_text[type(rel)]} {rel.rhs}"
            for rel in _definedness_region_structured(fn, facts)]


def _region_texts_agree(pinned: str, fresh: str) -> bool:
    """Whether a recorded definedness region and a freshly computed one
    state the same thing, compared through the grammar's own normalize
    so spelling differences (glyphs, spacing) never read as drift."""
    from .grammar import normalize

    def canon(text: str) -> str:
        try:
            return " ".join(normalize(text or "").split())
        except Exception:
            return " ".join((text or "").split())
    return canon(pinned) == canon(fresh)


def _defined_expansion(fn, facts, cj) -> str:
    """Intent:
        The exact region `assuming is_defined(f)` quantifies over,
        computed and rendered, the negation of every raise region
        (explicit guards and registered partiality lemmas), each
        substituted with each claim call's own arguments, or "" when
        the function has no raise region at all: a total function's
        definedness premise carries no arrow, never a prose stand-in
        the grammar would refuse to read back.
    """
    from .symbolic._base import (NEGATED_REL as negate, NotSymbolic,
                                 _bind_params, _expr_to_sympy)
    guards = _collect_definedness_guards(fn, facts)
    if not guards:
        return ""
    try:
        params, _aggregate = _bind_params(fn, facts)
    except Exception:
        return ""
    conds: list[str] = []
    for src in (cj.lhs, cj.rhs):
        if not src:
            continue
        try:
            tree = ast.parse(str(src), mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            subs = {}
            ok = True
            for p, arg in zip(facts.params, node.args):
                sym = params.get(p)
                try:
                    val = _expr_to_sympy(arg, dict(params))
                except NotSymbolic:
                    ok = False
                    break
                if sym is None or isinstance(val, tuple):
                    ok = False
                    break
                subs[sym] = val
            if not ok:
                continue
            from .symbolic._base import REL_TEXT as op_text
            for cond, _exc in guards:
                try:
                    sub = cond.subs(subs, simultaneous=True)
                except Exception:
                    continue
                for text in _negated_guard_texts(sub, negate, op_text):
                    if text not in conds:
                        conds.append(text)
    if not conds:
        return ""
    return " and ".join(conds)


def _outside_definedness(fn, facts, cj):
    """Intent:
        A predicate over a claim's points: True where some call to f in
        the claim meets one of f's raise guards (the region `assuming f
        is defined` leaves out, exactly as the proof reads it), or where
        that cannot be decided at the point. Every point is outside when
        a call's arguments do not lift.
    """
    import sympy

    from .symbolic._base import NotSymbolic, _bind_params, _expr_to_sympy
    guards = _collect_definedness_guards(fn, facts)
    if not guards:
        return None
    try:
        params, _aggregate = _bind_params(fn, facts)
    except Exception:
        return lambda point: True
    regions: list = []
    for src in (cj.lhs, cj.rhs):
        if not src:
            continue
        try:
            tree = ast.parse(str(src), mode="eval")
        except SyntaxError:
            return lambda point: True
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            subs = {}
            for p, arg in zip(facts.params, node.args):
                sym = params.get(p)
                try:
                    val = _expr_to_sympy(arg, dict(params))
                except NotSymbolic:
                    return lambda point: True
                if sym is None or isinstance(val, tuple):
                    return lambda point: True
                subs[sym] = val
            for cond, _exc in guards:
                regions.append(cond.subs(subs, simultaneous=True))

    def outside(point: dict) -> bool:
        for region in regions:
            values = {}
            for sym in region.free_symbols:
                value = point.get(str(sym))
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not math.isfinite(value):
                    return True
                values[sym] = _exact_rational(value)
            try:
                truth = region.subs(values)
            except Exception:
                return True
            if truth is sympy.false:
                continue
            return True
        return False
    return outside


def _refused_by_own_guards_at(fn, facts, cj):
    """Intent:
        A predicate over a claim's points: True where some call to f in
        the claim, executed at the point, is refused by one of f's own
        guards (`deliberate_raise`). A call whose arguments do not read
        as numbers at the point is not refused here: the claim's own
        evaluation runs it and judges what it does.
    """
    from .symbolic._base import NotSymbolic, _bind_params, _expr_to_sympy
    try:
        params, _aggregate = _bind_params(fn, facts)
    except Exception:
        return None
    calls: list = []
    for src in (cj.lhs, cj.rhs):
        if not src:
            continue
        try:
            tree = ast.parse(str(src), mode="eval")
        except SyntaxError:
            return None
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "f"
                    and len(node.args) == len(facts.params)
                    and not node.keywords):
                continue
            try:
                args = [_expr_to_sympy(arg, dict(params)) for arg in node.args]
            except NotSymbolic:
                continue
            if any(isinstance(a, tuple) for a in args):
                continue
            calls.append(args)
    if not calls:
        return None

    def refused(point: dict) -> bool:
        values = {}
        for name, sym in params.items():
            value = point.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                continue
            values[sym] = _exact_rational(value)
        for args in calls:
            call: "dict | None" = {}
            for p, arg in zip(facts.params, args):
                try:
                    exact = arg.subs(values) if hasattr(arg, "subs") else arg
                    if getattr(exact, "free_symbols", None):
                        raise ValueError(p)
                    value = float(exact)
                except Exception:
                    call = None
                    break
                call[p] = (int(value) if facts.param_kinds.get(p) == "int"
                           and value.is_integer() else value)
            if call is None:
                continue
            try:
                _call_by_name(fn, call)
            except Exception as exc:
                if deliberate_raise(exc, fn):
                    return True
        return False
    return refused


def _calling_scope() -> dict:
    """Intent:
        The merged local variables of every non-mathema frame on the
        current call stack, nearest frame winning a name collision,
        the "functions declared as local variables" a claim's bare
        call name can resolve against (a notebook cell's helper, a
        test function's nested def).

    Notes:
        Walk capped at 25 frames. Only read, never kept: the returned
        dict is a plain snapshot, holding no frame references.
    """
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    merged: dict = {}
    frame = inspect.currentframe()
    try:
        f = frame.f_back if frame is not None else None
        for _ in range(25):
            if f is None:
                break
            path = os.path.abspath(f.f_code.co_filename)
            if not path.startswith(pkg_dir + os.sep):
                for k, v in f.f_locals.items():
                    merged.setdefault(k, v)
            f = f.f_back
    finally:
        del frame
    return merged


def _premise_call_names(cj, existing: set) -> list[str]:
    """Intent:
        The call names in the claim's `assuming` clause that
        `_unbound_call_names` lists for a law's sides, read conjunct by
        conjunct (`_split_top_and`), each as Python reads it once
        normalized; a conjunct that does not read as Python lists none.
    """
    raw = (getattr(cj, "assuming", None) or "").strip()
    if not raw:
        return []
    text = re.sub(r"^assuming\s+", "", raw).strip()
    found: list[str] = []
    for part in _split_top_and(text):
        for name in _unbound_call_names(normalize(part.strip()), "", existing):
            if name not in found:
                found.append(name)
    return found


def _bind_scope_functions(cj, fn) -> str:
    """Intent:
        Resolve a claim's unbound call names (`budget_line(...)` with
        no `funcs=` entry) against the target function's own module
        scope, then the calling scope's local variables, so a claim
        can reference a sibling function by name the way it references
        `f`. Returns a note suffix naming every binding made
        (terse input, explicit output), or "" when nothing resolved.

    Notes:
        An explicit `funcs=`/`let` binding always wins (its names are
        never rescanned); only plain Python functions bind (never a
        class or other callable, which probing would then construct).
        A name that resolves nowhere is left alone, the existing
        failure paths report it.
    """
    # an entry whose value is its own name is claim()'s parse-time
    # placeholder for a bare call name, exactly what this resolver
    # exists to fill in; a real binding (callable or dotted ref) is
    # never rescanned
    really_bound = {n for n, v in cj.funcs.items() if v != n}
    cj.under_test = cj.under_test | {n for n, v in cj.funcs.items()
                                     if v != n and _is_under_test(v, fn)}
    wanted = [n for n, v in cj.funcs.items() if v == n]
    wanted += [n for n in _unbound_call_names(cj.lhs, cj.rhs, really_bound)
               if n not in wanted]
    wanted += [n for n in _premise_call_names(cj, really_bound)
               if n not in wanted]
    if not wanted:
        return ""
    fn_scope = module_scope(fn)
    caller_scope: dict | None = None
    bound = []
    for name in wanted:
        target, where = None, None
        v = fn_scope.get(name)
        if inspect.isfunction(v):
            target, where = v, "f's module"
        else:
            if caller_scope is None:
                caller_scope = _calling_scope()
            v = caller_scope.get(name)
            if inspect.isfunction(v):
                target, where = v, "the calling scope"
        if target is not None:
            cj.funcs[name] = target
            cj.scope_bound = cj.scope_bound | {name}
            if _is_under_test(target, fn):
                # the function under test by its own name is f
                cj.under_test = cj.under_test | {name}
                continue
            bound.append(f"{name} = {getattr(target, '__module__', '?')}"
                         f".{getattr(target, '__qualname__', name)} ({where})")
    return "; bound " + ", ".join(bound) if bound else ""


def _system_reach(cj) -> "str | None":
    """Intent:
        Why a function the claim names reaches the system, or None: a
        dotted reference resolved along its whole path, and a bare call
        name bound from the function's module or the calling scope
        judged by the function it bound to.
    """
    from ._claim_reach import object_refusal, walk_refusal
    for name, ref in sorted((cj.funcs or {}).items()):
        if isinstance(ref, str):
            if ref == name or "." not in ref or ":" in ref:
                continue
            said = walk_refusal(ref)
        elif name in (cj.scope_bound or ()):
            said = object_refusal(
                ref, f"{name} = {getattr(ref, '__module__', '?')}."
                     f"{getattr(ref, '__qualname__', name)}")
        else:
            continue
        if said is not None:
            return said
    return None


def _third_party_warnings(cj, fn) -> list:
    """Intent:
        One warning per function the claim names that is third-party
        code whose effects mathema cannot establish
        (`_claim_reach.third_party_warning`): a dotted `let` binding,
        and a bare call name bound from the function's module or the
        calling scope. Empty for mathema itself, the author's own
        project and a function whose effects are established; a call
        the claim makes that passes a value to `out`, by keyword or by
        position, writes its argument, so its effects are never
        established. The project is the one `_project_root` finds.
    """
    from ._claim_reach import call_writes_argument, third_party_warning
    own = getattr(fn, "__module__", "") or ""
    root = _project_root(fn)
    calls: dict = {}
    for side in (cj.lhs, cj.rhs, cj.assuming):
        try:
            tree = ast.parse(side or "0", mode="eval")
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                calls.setdefault(n.func.id, []).append(
                    (len(n.args), [k.arg for k in n.keywords]))

    def writes(name: str, obj) -> bool:
        return obj is not None and any(
            call_writes_argument(obj, n, kw) for n, kw in calls.get(name, ()))

    out: list = []
    for name, ref in sorted((cj.funcs or {}).items()):
        if isinstance(ref, str):
            if ref == name or "." not in ref or ":" in ref:
                continue
            obj = _resolve_bound_ref(ref)
            said = third_party_warning(f"let {name} = {ref}", obj, ref, own,
                                       root, writes_argument=writes(name, obj))
        elif name in (cj.scope_bound or ()):
            path = (f"{getattr(ref, '__module__', '?')}."
                    f"{getattr(ref, '__qualname__', name)}")
            said = third_party_warning(f"{name} = {path}", ref, path, own,
                                       root, writes_argument=writes(name, ref))
        else:
            continue
        if said is not None and said not in out:
            out.append(said)
    return out


def _project_root(fn) -> str:
    """Intent:
        The project a function belongs to: the nearest directory above
        its source file holding a pyproject.toml, else the working
        directory, as for a callable standing for a function another
        frontend read (`analysis.foreign_body`).
    """
    from .analysis import foreign_body
    try:
        source = ("" if foreign_body(fn)
                  else inspect.getsourcefile(fn) or "")
    except (TypeError, OSError):
        source = ""
    here = os.path.dirname(os.path.abspath(source)) if source else ""
    while here:
        if os.path.exists(os.path.join(here, "pyproject.toml")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return "."


def _resolve_bound_ref(ref: str):
    """Intent:
        A claim's dotted function reference resolved to its callable,
        or None when it does not resolve or reaches the system
        (`_claim_reach.walk_refusal`).
    """
    from ._claim_reach import walk_refusal
    if "." in ref and ":" not in ref and walk_refusal(ref) is not None:
        return None
    return _resolve_func_ref(ref)


def _validate(src: str, param_names: set[str],
              funcs: frozenset = frozenset()) -> tuple:
    """AST-whitelist an expression; returns (code, auxiliary names).
    `funcs` are extra callable letters a claim has bound (g, h, ...)."""
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise InvalidConjecture(f"unparseable law {src!r}") from e
    callable_names = {"f"} | funcs | set(_SAFE_FUNCS) | set(linalg.VOCABULARY)
    # a call's own function-position Name (`sin` in `sin(x)`) is a
    # legitimate reference to a recognized function; a bare Name with
    # the same text (`sin` on its own) is the mistake the reserved-name
    # check below exists to catch. `ast.walk` visits both through the
    # identical Name branch with no structural difference between them,
    # so the only way to tell them apart is to know in advance which
    # Name objects are sitting in a Call's own `func` slot.
    call_func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    aux: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            # the security refusal, distinct from the generic node
            # whitelist below: a dunder reach-in is never a law,
            # whichever route would evaluate it
            raise InvalidConjecture(
                f"disallowed attribute {node.attr!r} in {src!r}")
        if isinstance(node, ast.Attribute):
            # the transpose of any vector or matrix expression (`A.T`,
            # `f(A).T`), or a bundled parameter's field read
            # (`self.rate`, `cfg.a`, a table's column `df.returns`):
            # one level deep, rooted at a plain name, never a dunder
            if node.attr == "T":
                continue
            if not (isinstance(node.value, ast.Name)
                    and not node.value.id.startswith("__")
                    and not node.attr.startswith("__")):
                raise InvalidConjecture(
                    f"only a parameter's own field may be read by "
                    f"attribute in a law ({src!r})")
            continue
        if not isinstance(node, _ALLOWED_NODES):
            raise InvalidConjecture(
                f"{type(node).__name__} is not allowed in a law ({src!r})")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) \
                    or node.func.id.startswith("__"):
                raise InvalidConjecture(f"disallowed call in {src!r}")
            if node.func.id not in callable_names:
                called = node.func.id
                raise InvalidConjecture(
                    f"unrecognized call {called!r} in {src!r}, not a known "
                    f"math function, and no function of that name was found "
                    f"in f's module or the calling scope (bind one "
                    f"explicitly with funcs={{{called!r}: <function>}})")
        if isinstance(node, ast.Name) and id(node) not in call_func_ids:
            if node.id.startswith("__"):
                raise InvalidConjecture(f"disallowed name {node.id!r}")
            # a real parameter's own name always wins over any reserved
            # meaning; a function can have a parameter literally named
            # `d`, and a claim referencing it bare is correct usage, not
            # a missing call, regardless of what `d(...)` would mean.
            if node.id not in param_names:
                if is_reserved(node.id) or node.id in _SAFE_FUNCS:
                    raise InvalidConjecture(
                        f"{node.id!r} is reserved for its call form "
                        f"({node.id}(...)), not usable as a plain variable")
                # a bare math constant (pi/e that isn't a parameter) is
                # NOT an aux free variable; it binds to its real value
                # in the probe env below, matching the derive route's
                # _MATH_ATTRS rather than being sampled randomly
                if node.id not in callable_names and node.id not in MATH_CONSTANTS:
                    aux.add(node.id)
    if "f" in param_names:
        # a parameter named f: the bare name reads the parameter, and
        # each call f(...) reaches the function under test as F_CALL
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "f":
                node.func.id = F_CALL
    products = _exact_products(tree)
    code = compile(products, "<conjecture>", "eval")
    from ._exact_side import register_source
    from ._restricted_eval import register_tree
    register_source(code, src, tree)
    register_tree(code, products)
    return code, aux


def _exact_products(tree):
    """A copy of a claim's tree with each `a @ b` written as the call
    `_linalg_eval.matmul(a, b)` and each `a + b` (`-`, `*`, `/`, `**`)
    as `_linalg_eval.arith("+", a, b)`: exact entry by entry when an
    operand is an array of finite real numbers, the operands' own
    operator otherwise."""
    import copy

    from ._linalg_eval import ARITH, MATMUL
    arithmetic = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
                  ast.Pow: "**"}

    class _Products(ast.NodeTransformer):
        def visit_BinOp(self, node):
            self.generic_visit(node)
            if isinstance(node.op, ast.MatMult):
                return ast.copy_location(ast.Call(
                    func=ast.Name(id=MATMUL, ctx=ast.Load()),
                    args=[node.left, node.right], keywords=[]), node)
            op = arithmetic.get(type(node.op))
            if op is not None:
                return ast.copy_location(ast.Call(
                    func=ast.Name(id=ARITH, ctx=ast.Load()),
                    args=[ast.Constant(value=op), node.left, node.right],
                    keywords=[]), node)
            return node
    return ast.fix_missing_locations(_Products().visit(copy.deepcopy(tree)))



def _instance_bundles(fn, facts) -> dict:
    """Intent:
        The parameters that sample as INSTANCES rather than scalars:
        {param: (cls_or_None, field_names)}. A dataclass-annotated
        parameter (or a method's self on a dataclass) constructs
        normally over its declared numeric fields; a plain simple
        class samples the fields the body reads and builds the
        instance as `object.__new__(cls)` + setattr, the declared
        `param.field` domains are the validity contract, exactly as a
        scalar parameter's declared domain already is. A receiver a
        runtime type carries (a pandas Series) is no bundle: it is drawn
        as its type's values.
    """
    import dataclasses as _dc

    from .runtime_types._receivers import method_receiver, receiver_fields
    from .symbolic._base import _dataclass_field_names
    from .runtime_types import realised_parameters
    out: dict = {}
    receiver = method_receiver(fn)
    if receiver is not None and receiver[0] in realised_parameters(facts):
        # a receiver a runtime type carries (a pandas Series, a numpy
        # array) is drawn as that type's values and realised by its adapter
        receiver = None
    if receiver is not None and facts.params and facts.params[0] == receiver[0]:
        # a method's receiver: an instance of its class, drawn by the
        # fields it is known to hold, a dataclass's even without source
        fields = receiver_fields(receiver[1], facts.tree, receiver[0])
        if fields is not None:
            out[receiver[0]] = (receiver[1], list(fields))
            from ._shape_evidence import generated_ordering
            ordering = generated_ordering(fn)
            if ordering is not None and ordering[1] is receiver[1]:
                # a generated ordering compares two instances of its class
                out[ordering[0]] = (receiver[1], list(fields))
    if facts.tree is None:
        return out
    try:
        sig = callable_signature(fn)
    except (TypeError, ValueError):
        sig = None
    for p in facts.params:
        ann = sig.parameters[p].annotation if sig and p in sig.parameters \
            else None
        if ann is not None and _dc.is_dataclass(ann):
            fields = _dataclass_field_names(ann)
            if fields:
                out[p] = (ann, fields)
    return out


def _shape_constraints(assumption, resolver):
    """Intent:
        Premise constraints on dimension sizes, keyed by the
        resolver's canonical dimension keys: `(lo, hi, groups)` where
        `lo`/`hi` bound a key against a constant and `groups` are sets
        of keys an `==` forces to one size. The resolver already
        unifies shared marker names structurally, so only cross-key
        equalities and constant bounds come from premises here.

    Notes:
        Returns `(None, None, None)` when no premise touches a
        dimension. The rejection filter still guards every conjunct,
        so an unplanned constraint is a wasted draw, never a wrong
        verdict.
    """
    import ast as _ast

    if not assumption:
        return None, None, None
    marker_names = resolver.marker_names()

    def dim_key(node):
        if (isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name)
                and node.func.id == "dim" and len(node.args) == 2
                and isinstance(node.args[0], _ast.Name)
                and isinstance(node.args[1], _ast.Constant)):
            return resolver.key(node.args[0].id, int(node.args[1].value))
        if (isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name)
                and node.func.id == "dim" and len(node.args) == 1
                and isinstance(node.args[0], _ast.Name)):
            # `dim(a)` is the first axis, `dim(a, 0)`
            return resolver.key(node.args[0].id, 0)
        if isinstance(node, _ast.Name) and node.id in marker_names:
            return node.id
        return None

    def const(node):
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
            return int(node.value)
        return None

    groups: list = []
    lo: dict = {}
    hi: dict = {}
    saw = False
    for acj in assumption:
        try:
            ln = _ast.parse(acj.lhs, mode="eval").body
            rn = _ast.parse((acj.rhs or ""), mode="eval").body
        except SyntaxError:
            continue
        lk, rk = dim_key(ln), dim_key(rn)
        lc, rc = const(ln), const(rn)
        if acj.relation == "==" and lk is not None and rk is not None:
            if lk != rk:
                saw = True
                groups.append({lk, rk})
        elif lk is not None and rc is not None:
            saw = True
            if acj.relation in (">=", ">", "=="):
                lo[lk] = max(lo.get(lk, 1), rc + (1 if acj.relation == ">" else 0))
            if acj.relation in ("<=", "<", "=="):
                hi[lk] = min(hi.get(lk, 64), rc - (1 if acj.relation == "<" else 0))
        elif rk is not None and lc is not None:
            saw = True
            if acj.relation in ("<=", "<", "=="):
                lo[rk] = max(lo.get(rk, 1), lc + (1 if acj.relation == "<" else 0))
            if acj.relation in (">=", ">", "=="):
                hi[rk] = min(hi.get(rk, 64), lc - (1 if acj.relation == ">" else 0))
    if not saw:
        return None, None, None

    merged: list = []
    for g in groups:
        hit = [m for m in merged if m & g]
        for m in hit:
            merged.remove(m)
        merged.append(set().union(g, *hit))
    return lo, hi, merged


def _single_point(bound) -> "float | None":
    """The one value a bound admits when it is a single point (`let c
    be 2.0` reads as the interval [2.0, 2.0]), else None."""
    from .domain import _sentinel_piece
    pieces = [p for p in getattr(bound, "pieces", None) or ()
              if not _sentinel_piece(p)]
    if len(pieces) == 1 and isinstance(pieces[0], tuple) \
            and not isinstance(pieces[0], frozenset):
        lo, hi = pieces[0]
        if isinstance(lo, (int, float)) and lo == hi:
            return lo
    if isinstance(bound, tuple) and len(bound) == 2 and bound[0] == bound[1] \
            and isinstance(bound[0], (int, float)):
        return bound[0]
    return None


def call_defaults(fn, cj) -> "tuple[dict, dict, str | None]":
    """Intent:
        How a claim about a library function (a key of a registered
        `compendium:` file) calls it, beyond the parameters it
        samples: `(kept, pins, problem)`. `kept` maps each parameter
        with a default that the claim neither binds, pins nor names to
        that default; `pins` maps each parameter the claim pins (`let
        axis be 0`, `let keepdims be True`) to its value; `problem`
        names a pinned parameter the function does not have. For any
        other function nothing is kept (its defaulted parameters are
        sampled like the rest), a `None`/`True`/`False` pin is passed,
        and a number pin is passed for a parameter a call to f leaves
        out; where every call passes it, it stays a single-point bound.

    Notes:
        A number spelled `let p be 2` is a single-point bound, so it
        is a pin when `p` is a parameter, and a pin of a parameter that
        no longer exists when the claim's text never reads `p`; an
        integral point is passed as an int.
    """
    import re

    from .compendium import library_key_of
    key = library_key_of(fn)
    # a pin written in the call (`f(a, axis=1)`) is a pin as `let axis
    # be 1` is, except for a name the claim binds with `for`: that name
    # is drawn from its domain, and the literal is only the call's
    # argument
    bound = cj.domain or {}
    pins = {**{p: v for p, v in _pins_in_calls(cj).items() if p not in bound},
            **dict(getattr(cj, "param_pins", None) or {})}
    if key is None and not pins and not any(
            _single_point((cj.domain or {}).get(n)) is not None
            for n in (cj.free_vars or ())):
        return {}, {}, None
    try:
        sig = callable_signature(fn).parameters
    except (TypeError, ValueError):
        return {}, {}, None
    if key is None:
        # any other function: a literal pin is passed, a number pin on
        # a parameter some call to f leaves out is passed to that call,
        # and every defaulted parameter is sampled
        for name in sorted(cj.free_vars or ()):
            point = _single_point((cj.domain or {}).get(name))
            if point is None or name not in sig or name in pins \
                    or not _some_call_omits(cj, fn, name):
                continue
            pins[name] = (int(point) if isinstance(point, float)
                          and point.is_integer() else point)
        missing = sorted(p for p in pins if p not in sig)
        name = getattr(fn, "__qualname__", None) or "the function"
        return {}, {p: v for p, v in pins.items() if p in sig}, (
            f"{', '.join(missing)} {'is not a parameter' if len(missing) == 1 else 'are not parameters'} "
            f"of {name}, so the pin names nothing to pass"
            if missing else None)
    text = " ".join(str(t) for t in (cj.lhs, cj.rhs, cj.assuming) if t)
    # a name followed by a single `=` is a keyword argument of a grammar
    # word (`var(m, ddof=1)`), not a read of that name
    named = set(re.findall(r"\b([A-Za-z_]\w*)\b(?!\s*=(?!=))", text))
    # a method whose library states no signature takes a pin of any
    # name, passed on as a keyword
    any_keyword = bool(getattr(fn, "__mathema_unstated_signature__", False))

    def takes(p) -> bool:
        return p in sig or any_keyword
    for name in sorted(cj.free_vars or ()):
        point = _single_point((cj.domain or {}).get(name))
        if point is None or (not takes(name) and name in named):
            continue
        pins[name] = (int(point) if isinstance(point, float)
                      and point.is_integer() else point)
    missing = sorted(p for p in pins if not takes(p))
    problem = (f"{', '.join(missing)} {'is not a parameter' if len(missing) == 1 else 'are not parameters'} "
               f"of {key}, so the pin names nothing to pass"
               if missing else None)
    kept = {p: param.default for p, param in sig.items()
            if param.default is not param.empty
            and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
            and p not in (cj.domain or {}) and p not in pins
            and p not in named}
    return kept, {p: v for p, v in pins.items() if takes(p)}, problem


def _pins_in_calls(cj) -> dict:
    """The keyword arguments every call to f in the claim passes as the
    same literal value (`f(a, axis=1)`), `{name: value}`."""
    seen: dict = {}
    calls = 0
    sides = [cj.lhs, cj.rhs, *[t for link in (cj.links or ()) for t in (link[0], link[2])]]
    for src in sides:
        try:
            tree = ast.parse(src or "0", mode="eval")
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "f"):
                continue
            calls += 1
            for k in n.keywords:
                if k.arg is None:
                    continue
                if isinstance(k.value, ast.Name) and k.value.id == "inf":
                    value = float("inf")
                else:
                    try:
                        value = ast.literal_eval(k.value)
                    except ValueError:
                        continue
                seen.setdefault(k.arg, []).append(value)
    return {name: values[0] for name, values in seen.items()
            if len(values) == calls and all(v == values[0] for v in values)}


def _with_pins(fn, pins: dict):
    """`fn` called with each pinned parameter a call leaves out passed at
    its pin (`let alpha be 2`); `fn` itself when nothing is pinned."""
    if not pins:
        return fn
    try:
        sig = callable_signature(fn)
    except (TypeError, ValueError):
        return fn

    def call(*a, **k):
        try:
            given = sig.bind_partial(*a, **k).arguments
        except TypeError:
            given = {}
        return _exits.call(fn, *a, **{**{p: v for p, v in pins.items() if p not in given},
                                      **k})
    return call


def pins_into_calls(cj, fn):
    """Intent:
        `cj` written with its pins in the call: each `let p be v` that
        pins a parameter of f (`call_defaults`) and that the claim reads
        nowhere else becomes the keyword `p=v` on every call to f that
        leaves `p` out (a call that passes `p` by keyword, even into f's
        `**kwargs`, keeps its own), and its `let` goes. `cj` unchanged when it pins
        nothing that can move.
    """
    import math
    import re
    from dataclasses import replace as _replace
    try:
        pins = call_defaults(fn, cj)[1]
        sig = callable_signature(fn)
    except Exception:
        return cj
    if not pins:
        return cj
    sides = [cj.lhs, cj.rhs, *[t for link in (cj.links or ()) for t in (link[0], link[2])]]
    read: set = set()
    for src in sides:
        # a keyword in a call names that callee's parameter, not a read
        stripped = re.sub(r"\b[A-Za-z_]\w*\s*=(?!=)", " ", src or "")
        read |= set(re.findall(r"\b[A-Za-z_]\w*\b", stripped))
    movable = {p: v for p, v in pins.items() if p not in read}
    if not movable:
        return cj

    def literal(v):
        if isinstance(v, float) and math.isinf(v):
            name = ast.Name(id="inf", ctx=ast.Load())
            return name if v > 0 else ast.UnaryOp(op=ast.USub(), operand=name)
        return ast.Constant(value=v)

    calls = [0]

    def rewrite(src):
        if not src:
            return src
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return src
        changed = False
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "f"):
                continue
            calls[0] += 1
            try:
                bound = sig.bind_partial(*([None] * len(n.args)),
                                         **{k.arg: None for k in n.keywords
                                            if k.arg is not None})
            except TypeError:
                continue
            passed = {k.arg for k in n.keywords if k.arg is not None}
            for p, v in movable.items():
                if p not in bound.arguments and p not in passed:
                    n.keywords.append(ast.keyword(arg=p, value=literal(v)))
                    changed = True
        return ast.unparse(tree) if changed else src

    links = [(rewrite(a), rel, rewrite(b)) for a, rel, b in (cj.links or ())]
    lhs, rhs = rewrite(cj.lhs), rewrite(cj.rhs)
    if not calls[0]:
        # a statement that calls f nowhere (a region row) keeps its let
        return cj
    return _replace(cj, lhs=lhs, rhs=rhs,
                    links=links if cj.links else cj.links,
                    free_vars=frozenset(cj.free_vars or ()) - set(movable),
                    domain={k: v for k, v in (cj.domain or {}).items()
                            if k not in movable},
                    param_pins={k: v for k, v in (cj.param_pins or {}).items()
                                if k not in movable})


def _some_call_omits(cj, fn, name: str) -> bool:
    """Whether some call to f in the claim's text binds no argument to
    the parameter `name`."""
    try:
        sig = callable_signature(fn)
    except (TypeError, ValueError):
        return False
    for src in (cj.lhs, cj.rhs):
        try:
            tree = ast.parse(src or "0", mode="eval")
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "f"):
                continue
            try:
                bound = sig.bind_partial(*([None] * len(n.args)),
                                         **{k.arg: None for k in n.keywords
                                            if k.arg is not None})
            except TypeError:
                continue
            if name not in bound.arguments:
                return True
    return False


def defaults_meta(kept: dict, pins: dict) -> dict:
    """Intent:
        The `mathema.defaults` record field: each parameter a library
        call passed at a value the claim did not sample, as the repr of
        that value (numpy's own no-value sentinel reads `<no value>`),
        a pinned one with `(pinned)` beside it.
    """
    out = {p: _value_text(v) for p, v in kept.items()}
    out.update({p: f"{_value_text(v)} (pinned)" for p, v in pins.items()})
    return dict(sorted(out.items()))


def _function_name(fn) -> str:
    """The dotted name a function is stated under: its library claim key
    (`numpy.mean`), else its module and qualified name."""
    from .compendium import library_key_of
    return library_key_of(fn) or (
        f"{getattr(fn, '__module__', '')}."
        f"{getattr(fn, '__qualname__', getattr(fn, '__name__', ''))}")


def _kept_in_calls(target, name: str, texts) -> dict:
    """Intent:
        Each parameter of `target` with a default that some call
        `name(...)` in `texts` leaves unpassed, mapped to that default.
    """
    import ast as _ast
    try:
        sig = callable_signature(target).parameters
    except (TypeError, ValueError):
        return {}
    kept: dict = {}
    for text in texts:
        try:
            tree = _ast.parse(str(text), mode="eval")
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            if not (isinstance(node, _ast.Call)
                    and isinstance(node.func, _ast.Name)
                    and node.func.id == name):
                continue
            given = {k.arg for k in node.keywords if k.arg}
            for i, (p, param) in enumerate(sig.items()):
                if param.default is param.empty or param.kind in (
                        param.VAR_POSITIONAL, param.VAR_KEYWORD):
                    continue
                positional = param.kind in (param.POSITIONAL_ONLY,
                                            param.POSITIONAL_OR_KEYWORD)
                if (positional and i < len(node.args)) or p in given:
                    continue
                kept[p] = param.default
    return kept


def claim_defaults(fn, cj) -> dict:
    """Intent:
        The `mathema.defaults` record field: for each function the claim
        calls at values it does not sample, keyed by the function's
        dotted name, the values passed (`defaults_meta`). The target
        contributes what `call_defaults` keeps and pins; a `let`-bound
        library function (`let g = numpy.sqrt`) contributes each
        defaulted parameter a call to it in the claim leaves unpassed.
    """
    from .compendium import library_key_of
    out: dict = {}
    kept, pinned, _problem = call_defaults(fn, cj)
    if kept or pinned:
        out[_function_name(fn)] = defaults_meta(kept, pinned)
    texts = [t for t in (cj.lhs, cj.rhs, cj.assuming) if t]
    for name, ref in sorted((cj.funcs or {}).items()):
        if ref == name:
            continue
        target = ref if callable(ref) else _resolve_bound_ref(str(ref))
        key = library_key_of(target) if target is not None else None
        if key is None or key in out:
            continue
        bound_kept = _kept_in_calls(target, name, texts)
        if bound_kept:
            out[key] = defaults_meta(bound_kept, {})
    return dict(sorted(out.items()))


def defaults_note(resolved: dict) -> str:
    """The note line for a `claim_defaults` result: the values each
    function was held at, the function named when there are several."""
    def values(held: dict) -> str:
        return ", ".join(f"{p}={v}" for p, v in held.items())
    if len(resolved) == 1:
        (held,) = resolved.values()
        return "held at their defaults: " + values(held)
    return "held at their defaults: " + "; ".join(
        f"{name} {values(held)}" for name, held in resolved.items())


def _value_text(value) -> str:
    text = repr(value)
    return "<no value>" if text in ("<no value>", "<NoValue>") else text


def _draw_trial_sizes(resolver, lo, hi, groups, rng, floor=None):
    """Sizes for one trial: the resolver draws one per distinct key
    (shared dims agree structurally), then premise equality groups
    collapse each to a single shared draw and premise bounds apply.
    `floor` is the resolver's round of guaranteed small draws."""
    sizes = resolver.draw_sizes(rng, lo, hi, floor=floor)
    for group in (groups or []):
        g_lo = max((lo.get(k, 1) for k in group), default=1)
        g_hi = min((hi.get(k, max(6, 4 * g_lo)) for k in group),
                   default=max(6, 4 * g_lo))
        n = max(1, g_lo) if floor == 0 else \
            rng.randint(max(1, g_lo), max(g_lo, g_hi))
        for k in group:
            sizes[k] = n
    return sizes


def _synth_instance(bundle, p: str, cj_domain: dict, rng, specials):
    """Intent:
        One sampled instance for a bundled parameter, built as its
        class builds one (`_receivers.construct_receiver`): every field,
        or every argument of the class's own constructor, drawn like a
        scalar parameter named `p.field` (its declared domain respected
        when one exists, an int field as an int). A draw the
        constructor refuses is drawn again.
    """
    from .probing import _synth
    cls, fields = bundle
    bound = cj_domain.get(p)
    if getattr(bound, "base_type", None) == "L":
        # the parameter is quantified over a language: its members are
        # the instances. A field the claim binds directly is redrawn
        # inside its bound, every other field keeps the language's
        # draw, and the instance is kept once it is still a member and
        # every path binding holds, within a bounded rejection
        from .domain import domain_contains, path_bindings_hold
        inst = None
        for _ in range(20):
            inst = _with_bound_fields(_synth("object", rng, bound), cls,
                                      fields, p, cj_domain, rng, specials)
            if path_bindings_hold(inst, p, cj_domain) \
                    and _still_member(inst, bound, domain_contains):
                break
        return inst
    from .runtime_types._receivers import construct_receiver
    return construct_receiver(
        cls, tuple((f, _field_kind(cls, f)) for f in fields),
        {f: cj_domain.get(f"{p}.{f}") for f in fields},
        lambda kind, b: _synth(kind, rng, b, specials=specials))


def _field_kind(cls, field: str) -> str:
    """Intent:
        The draw kind of a field of `cls`: `"int"` for a dataclass field
        annotated `int`, `"float"` otherwise.
    """
    import dataclasses as _dc
    if not (isinstance(cls, type) and _dc.is_dataclass(cls)):
        return "float"
    for f in _dc.fields(cls):
        if f.name == field:
            t = f.type
            spelled = t.strip().lower() if isinstance(t, str) else None
            return "int" if t is int or spelled == "int" else "float"
    return "float"


def _with_bound_fields(inst, cls, fields, p: str, cj_domain: dict, rng,
                       specials):
    """Intent:
        `inst` with every field the claim binds directly (`p.field`)
        drawn again inside its bound, as its own type draws it; the
        fields the claim leaves unbound keep their values. A dataclass
        is rebuilt with `dataclasses.replace`, any other instance is
        copied and the fields set on the copy. `inst` itself when the
        claim binds none of its fields or it is not an instance of
        `cls`.
    """
    import copy
    import dataclasses as _dc

    from .probing import _synth
    bound_fields = {f: cj_domain[f"{p}.{f}"] for f in fields or ()
                    if f"{p}.{f}" in cj_domain}
    if not bound_fields or not (isinstance(cls, type) and isinstance(inst, cls)):
        return inst
    values = {f: _synth(_field_kind(cls, f), rng, b, specials=specials)
              for f, b in bound_fields.items()}
    if _dc.is_dataclass(inst) and not isinstance(inst, type):
        try:
            return _dc.replace(inst, **values)
        except Exception:
            return inst
    out = copy.copy(inst)
    for f, v in values.items():
        setattr(out, f, v)
    return out


def _still_member(inst, bound, domain_contains) -> bool:
    """Intent:
        Whether `inst` is a member of the language domain `bound`; a
        membership test that raises counts as not a member.
    """
    try:
        return bool(domain_contains(inst, bound))
    except Exception:
        return False


def _emit_position(probe, conjectures: list, declared_order: dict) -> float:
    """Where a probe belongs in the returned list: its conjecture's own
    declared position, so dependency-driven adjudication order never
    leaks into what the caller sees. A float companion sits directly
    after the claim it was spawned from."""
    parent = (probe.meta or {}).get("mathema.companion_of")
    name = parent if parent is not None else probe.name
    for cj in conjectures:
        if cj.name == name:
            return declared_order.get(id(cj), 0) + (0.5 if parent else 0)
    return 0


def _with_empty_input_lines(probe: "Probe", ctx, fn, facts,
                            companions: bool, siblings: list = ()):
    """Intent:
        `(probe, lines)`: the claim's empty-input lines
        (`_empty_input.empty_input_lines`), and the claim itself,
        falsified with the witness of the first falsified line. A claim
        already falsified keeps its own witness; a skipped claim has no
        lines.
        Without `companions` (a caller asking for the claim alone, as
        for the float companion) the claim is its mathematics over
        non-empty inputs and no line is made. `siblings` are the claims
        checked beside it, whose literal calls at the empty input
        (`f([]) in {missing}`) state the empty policy.
    """
    if not companions or probe.verdict.startswith("skipped"):
        return probe, []
    assumption = (None if ctx.assumption is None else
                  [(a.lhs, a.relation, a.rhs) for a in ctx.assumption])
    try:
        from ._empty_input import empty_input_lines
        from ._empty_input import STATED
        lines = empty_input_lines(ctx.cj, fn, facts, ctx.cj_domain,
                                  assumption, [*siblings, *STATED.get()])
    except TimeoutError:
        raise
    except Exception:
        return probe, []
    unavailable = _unavailable_runtime_types(facts, ctx.cj_domain)
    if unavailable:
        return probe, [_dc_replace(
            line, verdict="skipped", counterexample=None,
            note=_not_run_words(unavailable),
            meta={**(line.meta or {}), "mathema.probe_gap": "input-synthesis"})
            for line in lines]
    broken = next((line for line in lines if line.verdict == "falsified"),
                  None)
    if broken is None or probe.verdict == "falsified":
        return probe, lines
    return _falsified_by_empty_input(probe, broken), lines


def _falsified_by_empty_input(probe: "Probe", broken: "Probe") -> "Probe":
    """Intent:
        `probe` falsified by its falsified empty-input line `broken`, with
        the claim's own finding over non-empty inputs kept in
        `meta["mathema.mathematics"]`.
    """
    from dataclasses import replace as _replace
    note = (f"{probe.note + '; ' if probe.note else ''}{broken.name} is "
            f"falsified: {broken.note}")
    # the verdict is the executed call's, so the route is the probe's;
    # a proof over the non-empty inputs stays in the sketch
    # the claim's own finding over non-empty inputs, kept as it was
    mathematics = {k: v for k, v in (("verdict", probe.verdict), ("route", probe.route),
                                     ("note", probe.note), ("n", probe.n))
                   if v is not None}
    meta = {**(probe.meta or {}), "mathema.empty_input": broken.name,
            "mathema.mathematics": mathematics,
            "mathema.witness_executed": True}
    return _replace(probe, verdict="falsified", route="probe",
                    counterexample=broken.counterexample, note=note,
                    meta=meta)


def _own_finding(probe: "Probe") -> "Probe":
    """`probe` as it was before its empty-input line falsified it: its
    own finding over non-empty inputs, from `meta["mathema.mathematics"]`."""
    from dataclasses import replace as _replace
    found = (probe.meta or {}).get("mathema.mathematics")
    if not (probe.meta or {}).get("mathema.empty_input") or not found:
        return probe
    meta = {k: v for k, v in (probe.meta or {}).items()
            if k not in ("mathema.empty_input", "mathema.mathematics",
                         "mathema.witness_executed")}
    return _replace(probe, verdict=found["verdict"], route=found.get("route"),
                    note=found.get("note"), n=found.get("n", probe.n),
                    counterexample=None, meta=meta)


def _merged_drawn(a: "dict | None", b: "dict | None") -> "dict | None":
    """Two `mathema.drawn` records as one: the entries added, the
    smallest and largest sizes over both; either alone as it is."""
    if not a or not b:
        return a or b
    if not (a.get("smallest") and b.get("smallest")):
        return a if a.get("smallest") else b
    return {**a,
            "smallest": [min(x, y) for x, y in zip(a["smallest"], b["smallest"])],
            "largest": [max(x, y) for x, y in zip(a["largest"], b["largest"])],
            "entries": (a.get("entries") or 0) + (b.get("entries") or 0)}


#: how strong each verdict a computation line can carry is, weakest first
_LINE_STRENGTH = {"falsified": 0, "invalidated": 0, "unknown": 1,
                  "skipped": 1, "holds": 2, "proven": 3}


def _fold_stand_in_draws(main: "Probe", companion: "Probe") -> None:
    """Intent:
        Fold a probe that stood in for an undecided derive into the
        `[float]` row spawned under it, so the claim has one computation
        line: the row's verdict becomes the weaker of the two (falsified
        when either is), its `n` the stand-in's draws plus the points the
        row itself ran, and the stand-in's `mathema.drawn` (merged with
        the row's own), `mathema.sampling` and `mathema.confidence` are
        carried onto the row, each with its meaning unchanged. The
        stand-in row keeps its verdict, `n` and meta. A row its
        empty-input line falsified is read by its own finding over
        non-empty inputs (`_own_finding`). Nothing changes unless that
        finding was reached on a probe route.
    """
    stood_in = _own_finding(main)
    if not str(stood_in.route or "").startswith("probe"):
        return
    weaker = min((stood_in.verdict, companion.verdict),
                 key=lambda v: _LINE_STRENGTH.get((v or "").split(":", 1)[0], 1))
    own = companion.n or 0
    meta = dict(companion.meta or {})
    main_meta = main.meta or {}
    drawn = main_meta.get("mathema.drawn")
    if drawn and (meta.get("mathema.drawn") or not own):
        meta["mathema.drawn"] = _merged_drawn(meta.get("mathema.drawn"), drawn)
    for key in ("mathema.sampling", "mathema.confidence",
                "mathema.sampling_plan"):
        if key in main_meta and key not in meta:
            meta[key] = main_meta[key]
    if stood_in.n or own:
        companion.n = (stood_in.n or 0) + own
    companion.verdict = weaker
    companion.meta = meta


def _emit_companion(out: list, companion: "Probe", parent: str) -> None:
    """Append a stamped float companion to the output, tagged with the
    claim it was spawned from and the family it belongs to."""
    companion.meta = {**(companion.meta or {}),
                      "mathema.companion_of": parent,
                      "mathema.family": FLOAT_FAMILY}
    out.append(companion)


def _lemma_conjuncts(lemmas: list, cj, cj_domain: dict) -> list:
    """Intent:
        The relations a set of discharged lemmas contribute to the
        proof of the claim that rests on them.

    Notes:
        A proven lemma is a true statement, so assuming it is plain
        modus ponens, but only where it was established. A lemma
        proven over `x in [0,10]` says nothing about `x = -3`, so
        contributing its relation to a claim quantified more widely
        would be unsound.

        The guard is deliberately strict: every parameter the lemma
        bounds must be bounded identically here. Equality needs no
        subset reasoning to be obviously right, and a sibling claim on
        the same function almost always shares its domain. A lemma
        whose region does not line up still gates and still caps; it
        simply does not lend its content.
    """
    contributed = []
    for lemma in lemmas:
        if not lemma.rhs or lemma.relation not in _ASSUMING_RELATIONS:
            continue
        if any(cj_domain.get(name) != bound
               for name, bound in (lemma.domain or {}).items()):
            continue
        for lhs, relation, rhs in (list(lemma.links or ())
                                   or [(lemma.lhs, lemma.relation,
                                        lemma.rhs)]):
            parsed = _parse_assuming_relation(f"{lhs} {relation} {rhs}")
            if parsed is not None:
                contributed.append(parsed)
    return contributed


def _premise_refs(cj) -> list:
    """Every sibling claim a verdict premise names (`assuming X holds
    and Y is proven`). Only this form is order-dependent, a borrowed
    relation (`assuming real_roots`) reads the sibling's *statement*,
    which is available whatever order the batch runs in."""
    clause = getattr(cj, "assuming", "") or ""
    if not clause:
        return []
    from .grammar import _ASSUMING_PREFIX
    body = _ASSUMING_PREFIX.sub("", clause).strip()
    names = []
    for part in _split_top_and(body):
        matched = _ASSUMING_VERDICT.match(part.strip())
        if matched is not None:
            names.append(matched.group(1))
    return names


def _adjudication_order(conjectures: list) -> tuple[list, set]:
    """Intent:
        `(order, in_cycle)`, the conjectures arranged so a claim's
        prerequisites are adjudicated before it, and the names caught
        in a premise cycle.

    Notes:
        A batch's declaration order is the author's, not a dependency
        statement: requiring a prerequisite to be written first made a
        forward reference skip for a reason that had nothing to do with
        the claim. Resolution is by name, and a name that appears twice
        cannot be resolved to one claim, so duplicates are left in
        place for the caller to reject rather than silently binding to
        the first.

        Anything not in a cycle keeps its declared position relative to
        its peers, a stable sort, so output order only moves where a
        dependency actually demanded it.
    """
    by_name: dict = {}
    for cj in conjectures:
        by_name.setdefault(cj.name, []).append(cj)
    unique = {name: rows[0] for name, rows in by_name.items() if len(rows) == 1}

    order: list = []
    placed: set = set()
    visiting: set = set()
    in_cycle: set = set()

    def visit(cj) -> None:
        if id(cj) in placed:
            return
        if id(cj) in visiting:
            in_cycle.add(cj.name)
            return
        visiting.add(id(cj))
        for ref in _premise_refs(cj):
            prerequisite = unique.get(ref)
            if prerequisite is None or prerequisite is cj:
                continue
            visit(prerequisite)
            if prerequisite.name in in_cycle:
                in_cycle.add(cj.name)
        visiting.discard(id(cj))
        placed.add(id(cj))
        order.append(cj)

    for cj in conjectures:
        visit(cj)
    return order, in_cycle


def _resolve_matrix_sugar(cj: "Conjecture", fn_matrix_names: frozenset) -> "Conjecture":
    """Apply the type-aware matrix sugar to an already-built claim using
    the names the function's signature declares to be matrices, unioned
    with the claim's own declared matrix domain. A claim built without
    the signature in view (a bare `claim("|A| == 1")` handed to
    `check_conjectures`, whose `A` is a matrix only by its parameter
    marker) is resolved here, at the one place the function is always
    known. Returns `cj` unchanged when nothing is a matrix or no sugar
    was present."""
    import dataclasses

    mats = frozenset(fn_matrix_names) | linalg.declared_matrix_names(cj.domain)
    if not mats:
        return cj
    links = cj.links
    if cj.raw and "|" in blank_strings(cj.raw) \
            and cj.relation not in ("raises",):
        # bars around a matrix fold to its determinant as the text is
        # read, so the text is read again knowing the signature's
        # matrices
        try:
            again = claim(cj.raw, name=cj.name, route=cj.route,
                          grammar=cj.grammar, matrix_names=mats)
        except InvalidConjecture:
            again = cj
        lhs, rhs, links = again.lhs, again.rhs, again.links
    else:
        lhs = linalg.apply_matrix_sugar(cj.lhs, mats)
        rhs = linalg.apply_matrix_sugar(cj.rhs, mats) if cj.rhs else cj.rhs
    if lhs == cj.lhs and rhs == cj.rhs:
        return cj
    grammar = cj.grammar
    if grammar == GRAMMAR and linalg.mentions_matrix_ops(lhs, rhs):
        grammar = f"{GRAMMAR}/linalg"
    return dataclasses.replace(cj, lhs=lhs, rhs=rhs, links=links,
                               grammar=grammar)


def _effective_facts(fn, facts=None):
    """Intent:
        The facts to adjudicate `fn` under: the caller's when given,
        else `analysis.effective_facts(fn)` (the callable's injected
        `__mathema_facts__` when it carries them, else analysis of its
        source). Facts carrying a KOINE document and no syntax tree are
        read through the document either way. A callable with neither
        (a builtin, a function defined through `exec` or `python -c`, a
        method a dataclass generates) gets the documentation-only facts
        `mathema.check` reads it by, its parameter kinds taken from its
        signature, so both entries adjudicate it alike.
    """
    if facts is not None:
        return hydrated(facts)
    try:
        return effective_facts(fn)
    except SourceUnavailable:
        from . import _doc_only_facts
        return _doc_only_facts(fn)


def _receiver_params_bound(fn, facts, conjectures):
    """Intent:
        The facts of a library method read as a function of its
        receiver (`runtime_types.receiver_form`), with each positional
        parameter that has a default (`lower=None` of
        `pandas.Series.clip`) and that some claim binds in its domain
        added to the parameters, in signature order, so that claim
        samples it and passes it. Any other function's facts are
        returned as they are.
    """
    import dataclasses
    if getattr(fn, "__mathema_receiver_params__", None) is None:
        return facts
    try:
        sig = callable_signature(fn).parameters
    except (TypeError, ValueError):
        return facts
    bound = {name for cj in conjectures
             for name in (getattr(cj, "domain", None) or {})}
    extra = {name for name, param in sig.items()
             if name in bound and name not in facts.params
             and param.kind in (param.POSITIONAL_ONLY,
                                param.POSITIONAL_OR_KEYWORD)}
    if not extra:
        return facts
    params = [name for name in sig
              if name in extra or name in facts.params]
    params += [name for name in facts.params if name not in params]
    kinds = {**facts.param_kinds, **{name: "unknown" for name in extra}}
    return dataclasses.replace(facts, params=params, param_kinds=kinds)


@quiet_while_probing
def check_conjectures(fn, conjectures: list[Conjecture],
                      domain: dict | None = None, trials: int | None = None,
                      trials_downscale: float | None = None, facts=None,
                      extensive: bool = False,
                      known_premises: dict | None = None,
                      float_companions: bool = False,
                      pseudo_infinity=None,
                      trials_scale: float | None = None) -> list[Probe]:
    """Adjudicate proposed claims against the live function.

    Throughout, bars around one of the matrices `fn`'s signature
    declares read as its determinant, and the `abs` of such a matrix
    renders with its call spelling (`grammar.bars_over_matrices`).

    `trials` omitted (`None`) uses the same structural-risk-based
    adaptive budget `probe()`'s own laws always have
    (`probing._starting_budget`), a claim about a structurally
    riskier function gets more trials, the same signal either way,
    since a claim is adjudicated by the exact same shared sampling
    setup (`probing._prepare_sampling`) `probe()`'s remaining
    structural checks use, computed lazily, at most once per call,
    the first time some claim actually reaches a probe-needing
    attempt. A batch of route="derive" claims whose proofs all decide
    never triggers it at all (an UNDECIDED derive claim now falls back
    to probing, empirical evidence supersedes an unknown, and pays
    for the setup like any probe claim). An explicit `trials=` always
    wins.

    `trials_scale` is the same dev-loop knob probe() takes, clamped to
    (0, 1] (shrinks only) and floored the same way (never below
    `_RiskPolicy.min_trials_floor_when_scaled` or `len(_SPECIALS)`, see
    probe()'s own docstring for why), so a single `--trials-scale` flag
    turns down every probe-route check in one call's worth of claims at
    once, built-in laws and author-stated conjectures alike.

    `extensive` reaches a route="derive" claim's own case-split
    fallback (`symbolic._prove.try_prove`), widening its wall-clock cap
    when an ordinary proof attempt comes back undecided, and also
    widens the critical-point analysis behind a probe-route claim's own
    sampling the same way it does for `probe()` (see
    `probing._prepare_sampling`). Default `False`, same as `probe()`'s
    own `extensive`.

    `float_companions=True` makes every claim the derive route proves
    (route "derive" or "best") spawn its computation claim,
    `<name>[float]`, emitted directly after it: a derive `proven` is
    the mathematics in exact arithmetic, and the companion is the same
    relation executed against the real code in float (see
    `gates._float_companion`). A claim authored with route
    `derive:math_only` adjudicates as a derive claim and reports the
    mathematics line only: no companion (which its proof's meta states)
    and no policy row, the computation being outside its remit. `check()`, and so every CLI and
    store path, asks for companions; the default here keeps the
    adjudicator at one probe per claim.

    An object with `__call__` that wraps a function (a decorator written
    as a class) is adjudicated as the wrapped function only when its
    `__call__` is read (`_instance_callable.read_through`) and is shown to
    pass its parameters on and return the result unchanged. Any other use
    of the wrapped function in `__call__` is declined: every claim comes
    back `skipped` with the reason, and nothing is adjudicated.

    Returns one Probe per conjecture (plus any float companions): holds
    (n=…) / falsified (with the counterexample) / skipped (invalid law,
    nothing evaluable, or a different grammar entirely, see the
    `grammar` check below, tagged in `meta["mathema.foreign_grammar"]`
    so a caller can tell the two kinds of skip apart), each noting who
    proposed it.

    `pseudo_infinity` is the function level of the operational
    infinity (a claims-file entry's `pseudo_infinity:`, or
    `check(fn, pseudo_infinity=)`). Each claim's computation runs to
    the value resolved claim > function > `MATHEMA_PSEUDO_INFINITY`
    (`records.resolve_pseudo_infinity`, read once per call), else to the
    number representation's maximum; the derive route never reads it.
    Where the resolved value bounds an unbounded direction of a claim's
    effective domain, the claim's rows carry it with its level in
    `meta["mathema.pseudo_infinity"]`, and its computation rows show it
    as a `let` in front of their `condition` (P8).

    The bundled library claims (`compendium.ensure_bundled`) are
    applied before anything is adjudicated, unless a project layer is
    already installed.

    Raises:
        InvalidDomain: a function-level or `MATHEMA_PSEUDO_INFINITY`
            value that `let |inf| be` would refuse.
        ImportError: a registered claim family's package fails to load
            (`families._require_every_family`), before any claim runs.
    """
    families._require_every_family()
    from .probing import resolve_trials_downscale
    trials_scale = resolve_trials_downscale(trials_downscale, trials_scale)
    from ._instance_callable import read_through
    fn, not_read = read_through(fn)
    if not_read is not None:
        return [Probe(c.name, statement_text(c.relation, c.lhs, c.rhs),
                      "skipped", route=None, note=not_read)
                for c in (claim(c) if isinstance(c, str) else c
                          for c in conjectures)]
    from .types import matrix_param_names
    try:
        fn_mats = matrix_param_names(fn)
    except Exception:
        fn_mats = frozenset()
    try:
        facts = _effective_facts(fn, facts)
        runtime_mats = frozenset(p for p, k in facts.param_kinds.items()
                                 if k == "mat")
    except Exception:
        runtime_mats = frozenset()
    # the signature's matrices read the bars as determinants; those and
    # the matrix runtime types also render as matrices, their products
    # in written order
    # a policy claim is decided on the calls the other claims make, so
    # it is adjudicated after them
    built = [claim(c) if isinstance(c, str) else c for c in conjectures]
    for c in built:
        # a name bound to the function under test is f: nothing to `let`
        funcs = getattr(c, "funcs", None) or {}
        mine = {n for n, v in funcs.items() if v != n and _is_under_test(v, fn)}
        if mine:
            c.under_test = c.under_test | mine
    stated = [c for c in built if getattr(c, "relation", None) == "policy"]
    # the function's gates read every policy row, so they come last
    gates = [c for c in built if _policy_gate(c, fn, facts)]
    scalar_empty = [c for c in built if _empty_on_a_scalar(c, fn, facts)]
    from . import domain_relations
    between = [c for c in built
               if getattr(c, "relation", None) == domain_relations.RELATION]
    values = [c for c in built if getattr(c, "relation", None) != "policy"
              and c not in gates and c not in scalar_empty
              and c not in between]
    from ._empty_input import STATED
    # the claims checked here state the empty policy their value claims
    # read; a nested check (a chain's links) keeps the outer ones too
    stated_token = STATED.set((*STATED.get(), *built))
    try:
        out = _check_built(fn, built, values, stated, gates, scalar_empty,
                           fn_mats, runtime_mats, domain, trials,
                           trials_scale, facts, extensive, known_premises,
                           float_companions, pseudo_infinity)
        return _stamp_language_definitions(
            out + [_adjudicate_domain_relation(c, fn) for c in between], built, fn)
    finally:
        STATED.reset(stated_token)


def _tuple_members(bound) -> list:
    """The tuple members a finite set binding lists, in its order."""
    from .domain import Domain
    pieces = bound.pieces if isinstance(bound, Domain) else (bound,)
    return sorted((v for piece in pieces if isinstance(piece, frozenset)
                   for v in piece if isinstance(v, tuple)), key=repr)


def language_definition_stamp(cj, fn=None) -> dict:
    """Intent:
        The hash of the regular-language definition each language a
        claim names states now, by the language's text (`L[slug]`): the
        languages its bindings range over, the one on the right of
        `in`, and both sides of a relation between domains. A language
        that does not resolve, or states no definition this core reads,
        is left out. With `fn`, a pattern validator a registered word
        reads, the language of its membership statement (`L[<base>,
        <word> (<pattern>)]`) is in the map too, so the pattern the
        function reads is part of what the record rests on. The map is
        what a row is stamped with
        (`mathema.language_definitions`) and what verify compares a
        record against.
    """
    from . import regular
    from .languages import _term_of, resolve_language
    stamp: dict = {}
    for ref in _named_languages(cj, fn):
        try:
            document = _term_of(resolve_language(ref))
            if regular.is_definition(document):
                stamp[repr(ref)] = regular.term_hash(document)
        except Exception:
            continue
    return stamp


def _named_languages(cj, fn=None) -> list:
    """The languages `language_definition_stamp` reads for a claim, as
    `LanguageRef`s."""
    from . import domain_relations
    from .domain import Domain, LanguageRef
    bounds = [*(getattr(cj, "domain", None) or {}).values(), getattr(cj, "rhs_bound", None)]
    if getattr(cj, "relation", None) == domain_relations.RELATION:
        try:
            stated = domain_relations.parse(f"{cj.lhs} {cj.rhs}")
        except domain_relations.InvalidDomainRelation:
            stated = None
        for rel in (stated.relations if stated is not None else ()):
            bounds.extend((rel.left.bound, rel.right.bound))
    named: list = []
    for bound in bounds:
        if isinstance(bound, LanguageRef):
            named.append(bound)
        elif isinstance(bound, Domain):
            named.extend(p for p in bound.pieces if isinstance(p, LanguageRef))
    if fn is not None:
        try:
            statement = _validator_statement(fn, getattr(cj, "domain", None) or {})
        except Exception:
            statement = None
        if isinstance(statement, tuple):
            named.append(statement[3])
    return named


def _language_membership_stamp(cj, fn=None, languages=None) -> dict:
    """Intent:
        The identity of the code behind each named language's
        `contains()` (`_code_identity.membership_identity`), by the
        language's text, for the languages `language_definition_stamp`
        reads, or only those in `languages` when given; and, for a
        validator whose exception message reads module-level text
        constants, the identity of each constant's value, by
        `<module>.<name>`. A language that does not resolve is left
        out. A row whose verdict rests on a
        definition having been checked against the language's
        membership is stamped with it (`mathema.language_memberships`),
        so an edit to that membership makes the record stale.
    """
    from ._code_identity import membership_identity
    from ._validators import read_validator
    from .languages import resolve_language
    stamp: dict = {}
    # a text constant a validator's message reads is part of what the
    # reading of the function rests on
    read = read_validator(fn) if fn is not None else None
    for name in getattr(read, "constants", ()):
        value = dict.get(getattr(fn, "__globals__", {}), name)
        if type(value) is str:
            stamp[f"{fn.__module__}.{name}"] = membership_identity(value)
    for ref in _named_languages(cj, fn):
        text = repr(ref)
        if languages is not None and text not in languages:
            continue
        try:
            stamp[text] = membership_identity(resolve_language(ref))
        except Exception:
            continue
    return stamp


def _stamp_language_definitions(rows: list, claims: list, fn=None) -> list:
    """Each row of a claim that names a defined language, its companion
    rows included, stamped with `language_definition_stamp`; a row whose
    verdict lists the definitions it assumed is also stamped with the
    membership identity of each of those languages
    (`_language_membership_stamp`)."""
    by_name = {c.name: c for c in claims}
    stamps = {c.name: language_definition_stamp(c, fn) for c in claims}
    for row in rows:
        meta = getattr(row, "meta", None) or {}
        name = meta.get("mathema.companion_of") or row.name
        stamp = stamps.get(name)
        if stamp:
            meta = {**meta, "mathema.language_definitions": stamp}
        assumed = {a.get("language") for a in
                   (meta.get("mathema.assumptions") or {}).get("definitions") or ()
                   if isinstance(a, dict)}
        if assumed and name in by_name:
            memberships = _language_membership_stamp(by_name[name], fn, assumed)
            if memberships:
                meta = {**meta, "mathema.language_memberships": memberships}  # :draft
        if meta:
            row.meta = meta
    return rows


def _adjudicate_domain_relation(cj, fn=None) -> "Probe":
    """Intent:
        The row for a claim relating two domains (`A subset B`):
        `proven` or `falsified` as the sets decide it, with the member
        a verdict rests on executed against both domains, or `unknown`
        with the reason.
    """
    from . import domain_relations
    statement = statement_text(cj.relation, cj.lhs, cj.rhs)
    meta = {**(cj.meta or {}), "mathema.surface": cj.source}
    try:
        stated = domain_relations.parse(statement)
    except domain_relations.InvalidDomainRelation as e:
        stated, why = None, str(e)
    else:
        why = f"{statement!r} is not a relation between two domains"
    if stated is not None and fn is not None:
        try:
            parameters = set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            parameters = set()
        clash = domain_relations.parameter_named_as_a_set(
            stated, cj.written or statement, parameters)
        if clash is not None:
            stated, why = None, clash
    if stated is None:
        return Probe(cj.name, statement, "skipped:misspecified", route=None, note=why,
                     meta={**meta, "mathema.invalid_conjecture": True})
    decision = domain_relations.decide(stated, cj.written or None)
    detail = {"relations": [[r.left.text, r.word, r.right.text] for r in stated.relations]}
    if decision.witness is not None:
        detail["witness"] = decision.witness
    if decision.budget is not None:
        detail["budget"] = decision.budget
    if decision.definitions:
        detail["definitions"] = decision.definitions
        if decision.witness is not None:
            # the verdict rests on a string run through the languages'
            # own membership, which no definition hash covers
            meta["mathema.rests_on_membership"] = sorted(decision.definitions)
    meta["mathema.domain_relation"] = detail
    if decision.verdict == "unknown":
        return Probe(cj.name, statement, "unknown", route="derive",
                     note=decision.reason, meta=meta, grammar=cj.grammar)
    meta["mathema.derive_route"] = decision.route
    path = {"smt": "smt: membership, regular language",
            "relate": "smt: membership, record language"}.get(decision.route, "domain sets")
    assumed = ""
    if decision.route in ("smt", "relate") and decision.assumptions is not None:
        # a verdict that rests on definitions says which, and how each stands
        from . import relate
        meta["mathema.assumptions"] = {
            "standard": (domain_relations.standard_assumptions() if decision.route == "smt"
                         else relate.standard_assumptions()),
            "definitions": decision.assumptions, "texts": decision.texts or []}
        assumed = "; " + domain_relations.assuming_text(decision.assumptions,
                                                        decision.verdict)
    if decision.verdict == "holds":
        # the terms decide it, and a term stated beside its code agreed
        # with the code at every value sampled: evidence, not a proof
        compared = sum(a["corroboration"].get("values compared", 0)
                       for a in decision.assumptions or ()
                       if isinstance(a, dict) and isinstance(a.get("corroboration"), dict))
        return Probe(cj.name, statement, "holds", route="probe", n=compared,
                     note=f"{decision.reason}{assumed}",
                     sketch=f"{path}: {decision.reason}{assumed}", meta=meta,
                     grammar=cj.grammar)
    if decision.verdict == "proven":
        return Probe(cj.name, statement, "proven", route="derive",
                     sketch=f"{path}: {decision.reason}{assumed}", meta=meta,
                     grammar=cj.grammar)
    # a falsified with no executed string rests on the definitions and
    # says so, as a proof does
    return Probe(cj.name, statement, "falsified", route="derive",
                 counterexample=decision.reason, note=f"{decision.reason}{assumed}",
                 sketch=f"{path}: {decision.reason}{assumed}" if assumed else None,
                 meta=meta, grammar=cj.grammar)


def _check_built(fn, built, values, stated, gates, scalar_empty, fn_mats,
                 runtime_mats, domain, trials, trials_scale, facts,
                 extensive, known_premises, float_companions,
                 pseudo_infinity):
    """Intent:
        `check_conjectures`' adjudication of the built claims: the
        value claims, then the stated policy rows, then the gates.
    """
    from . import policy as _policy
    from ._annotation_text import complex_parameters
    from .grammar import (_BAR_MATRICES, bars_over_matrices, complex_in_view,
                          matrices_in_view)
    with bars_over_matrices(fn_mats | _BAR_MATRICES.get()), \
            matrices_in_view(fn_mats | runtime_mats), _policy.batch(), \
            _policy.exceptions_of(fn), complex_in_view(complex_parameters(fn)), \
            families._checking(fn):
        remit = _policy.OUTSIDE_REMIT.set(_policy.OUTSIDE_REMIT.get())
        decisions = _EXACT_DECISIONS.set({})
        try:
            out = _around_failing_languages(lambda claims: _check_conjectures(
                fn, claims, domain=domain, trials=trials,
                trials_scale=trials_scale, facts=facts, extensive=extensive,
                known_premises=known_premises,
                float_companions=float_companions,
                pseudo_infinity=pseudo_infinity), values) if values else []
        finally:
            _EXACT_DECISIONS.get().clear()
            _EXACT_DECISIONS.reset(decisions)
            _policy.OUTSIDE_REMIT.reset(remit)
        # a derive:math_only claim reports the mathematics line alone;
        # what the computation does with a missing input is outside it
        from .gates import MATH_ONLY_ROUTE
        math_only = {c.name for c in values
                     if getattr(c, "route", None) == MATH_ONLY_ROUTE}
        for p in out:
            _policy.note_draws(p.name, p.n, None if p.name in math_only else
                               ((p.meta or {}).get("mathema.missing") or {}).get("origin"))
        if stated and facts is None:
            from . import analyze as _analyze
            facts = _analyze(fn)
        if stated:
            derived = _policy.guard_policies(facts, fn)
            clash = _policy.contradicting_policies(
                [_policy.policy_text(_policy.parse_policy(
                    (f"{c.assuming}, " if c.assuming else "") + f"{c.lhs} {c.rhs}".strip()))
                 for c in stated])
            if clash:
                from .records import statement_text as policy_statement_text

                def policy_statement(c):
                    return policy_statement_text("policy", c.lhs, c.rhs)
                for cj in stated:
                    out.append(Probe(cj.name, policy_statement(cj), "skipped:misspecified",
                                     route=None, note=clash,
                                     meta={"mathema.invalid_conjecture": True,
                                           "mathema.surface": cj.source}))
                stated = []
            for cj in stated:
                row = _policy.adjudicate(cj, fn, facts, domain or {}, derived)
                row.grammar = cj.grammar
                row.meta = {**(row.meta or {}), **(cj.meta or {})}
                row.meta.setdefault("mathema.surface", cj.source)
                _stamp_defaults(row, fn, cj)
                out.append(row)
        for cj in scalar_empty:
            out.append(Probe(cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
                             "skipped:misspecified", route=None,
                             note=f"{cj.lhs} is a scalar; empty applies to a container",
                             meta={"mathema.invalid_conjecture": True,
                                   "mathema.surface": cj.source}))
        if gates:
            facts = facts if facts is not None else _effective_facts(fn, None)
            guards = _policy.guard_policies(facts, fn)
            stated_rows = [p for p in out if (p.meta or {}).get("mathema.policy")]
            for cj in gates:
                row = _policy.safety_gate(cj, fn, facts, domain or {}, stated_rows,
                                          guards)
                row.grammar = cj.grammar
                row.meta = {**(row.meta or {}), **(cj.meta or {})}
                row.meta.setdefault("mathema.surface", cj.source)
                _stamp_defaults(row, fn, cj)
                out.append(row)
        witness = _policy.unrepeated_witness(_policy.active_batch())
        if witness:
            out = [_unrepeatable(p, witness) if p.name == "is_deterministic"
                   and p.verdict != "falsified" else p for p in out]
        for p in out:
            # a next step is the note's last line, its command last
            steps = (p.meta or {}).get("mathema.next_steps")
            if steps and not (p.note or "").endswith(steps[-1]):
                p.note = "\n".join([p.note or "", *steps]).lstrip("\n")
        return out


#: the claim the innermost running `_check_conjectures` is adjudicating,
#: as a one-key holder each `_around_failing_languages` call sets
_ADJUDICATING: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_adjudicating", default=None)

#: the hooks of the `languages.Language` protocol a language package
#: implements
_LANGUAGE_HOOKS = frozenset({"contains", "explain", "sample", "members",
                             "hazards", "outside", "shrink", "fields",
                             "render", "to_json"})


def _language_hook_failure(exc: BaseException) -> "tuple | None":
    """Intent:
        `(language name, hook)` when `exc` was raised inside a hook of
        a language (a frame of its traceback runs one of the protocol's
        hooks on an object that satisfies the protocol), the outermost
        such hook named; None for any other exception.
    """
    from .languages import language_problems
    tb = exc.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code.co_name in _LANGUAGE_HOOKS:
            owner = frame.f_locals.get("self")
            if owner is not None and not language_problems(owner):
                return owner.name, frame.f_code.co_name
        tb = tb.tb_next
    return None


def _around_failing_languages(run, claims: list) -> list:
    """Intent:
        `run(claims)`, the rows of the claims. `run` gives a claim whose
        adjudication a language's hook or a package's code raised in
        its row itself (`_check_conjectures`), and adjudicates the rest
        once. A raise that reaches here with a claim in hand (one
        `_check_conjectures` holds no boundary for) is caught here: that
        claim's row says so (`_language_raised_row`,
        `_package_raised_row`) and the other claims are adjudicated
        again without it, so one broken language or package never ends
        the check. That claim's row stands where it was declared
        (`_in_declared_order`), and what the aborted pass filed in the
        policy batch is forgotten (`_batch_mark`) before the other
        claims run again.

    Raises:
        TimeoutError: as `run` does.
        Exception: any exception `run` raises that no language hook
            raised, or that no claim of `claims` was being adjudicated
            when it was raised; for a package's raise with no claim of
            `claims` in hand, the package's own exception when no outer
            check is adjudicating a claim.
        families._PackageRaised: a package's raise with no claim of
            `claims` in hand, inside an outer check, whose claim in hand
            takes the row.
    """
    outer = _ADJUDICATING.get()
    faulted: list = []
    remaining = list(claims)
    while True:
        holder: dict = {"cj": None}
        token = _ADJUDICATING.set(holder)
        rewind = _batch_mark()
        try:
            rows = run(remaining) if remaining else []
            return _in_declared_order(rows, faulted, claims)
        except TimeoutError:
            raise
        except families._PackageRaised as raised:
            culprit = next((c for c in remaining if c is holder["cj"]), None)
            if culprit is None:
                if outer is not None:
                    raise
                raise raised.error from None
            rewind()
            faulted.append((culprit, _package_raised_row(culprit, raised)))
            remaining.remove(culprit)
        except Exception as exc:
            hook = _language_hook_failure(exc)
            culprit = next((c for c in remaining if c is holder["cj"]), None)
            if hook is None or culprit is None:
                raise
            rewind()
            faulted.append((culprit, _language_raised_row(culprit, hook, exc)))
            remaining.remove(culprit)
        finally:
            _ADJUDICATING.reset(token)


def _language_raised_row(cj, hook: tuple, exc: BaseException) -> "Probe":
    """Intent:
        The `skipped` row of a claim over a language whose hook raised:
        `hook` is `(language name, hook)` (`_language_hook_failure`) and
        `exc` the exception.
    """
    name, where = hook
    return Probe(
        cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
        "skipped", route=None,
        note=(f"L[{name}] raised {type(exc).__name__} in its "
              f"{where}(): {exc}; the claim cannot be evaluated "
              f"over that language"),
        meta={"mathema.surface": cj.source})


def _batch_mark():
    """Intent:
        A function that puts the active policy batch back as it is now:
        every call, draw and finding filed after this mark forgotten.
        A no-op with no batch active.
    """
    from . import policy as _policy
    current = _policy.active_batch()
    if current is None:
        return lambda: None
    lists = {name: len(getattr(current, name))
             for name in ("calls", "introduced", "unrepeatable", "undecided")}
    maps = {name: dict(getattr(current, name)) for name in ("draws", "origins")}

    def rewind() -> None:
        for name, n in lists.items():
            del getattr(current, name)[n:]
        for name, kept in maps.items():
            held = getattr(current, name)
            held.clear()
            held.update(kept)
    return rewind


def _in_declared_order(rows: list, faulted: list, claims: list) -> list:
    """Intent:
        `rows` with each `(claim, row)` of `faulted` placed before the
        first row of a claim declared after that claim, so a claim a
        language's or package's raise kept from a verdict keeps its
        place.
    """
    first: dict = {}
    for i, c in enumerate(claims):
        first.setdefault(c.name, i)
    index = {id(c): i for i, c in enumerate(claims)}
    waiting = sorted(((index.get(id(c), len(claims)), row) for c, row in faulted),
                     key=lambda pair: pair[0])
    out: list = []
    for row in rows:
        at = first.get(row.name)
        while waiting and at is not None and waiting[0][0] < at:
            out.append(waiting.pop(0)[1])
        out.append(row)
    out.extend(row for _, row in waiting)
    return out


#: the verdicts a family's probe may return
_FAMILY_PROBE_VERDICTS = frozenset({"proven", "falsified", "holds", "unknown",
                                    "skipped"})


def _family_probe_result(result, closed: bool = True,
                         by_core: bool = True, rerun=None) -> tuple:
    """Intent:
        A family probe's result as `(verdict, checked, cx, established,
        meta)` (`claim_families.split_probe_result`), its meta a copy,
        empty when it has none. With `closed`, the verdict must be one of
        `_FAMILY_PROBE_VERDICTS`; any other is read as skipped. Inside
        a check (`families._checking`) a falsification with no witness,
        from any family, is `unknown`, marked uncorroborated with the
        reason `corroboration.NO_WITNESS`; one whose witness mathema did
        not execute (`corroboration.witness_was_run`; the probe is
        mathema's own when `by_core`) is the same `unknown`, its reason
        `corroboration.WITNESS_NOT_RUN`, unless `rerun(counterexample)`
        runs the text witness through the call and reproduces it
        (`claim_families._ran_text_witness`), when the falsification
        stands with the meta of that run.

    Raises:
        ValueError: the result has the wrong number of elements, or,
            with `closed`, a verdict outside `_FAMILY_PROBE_VERDICTS`,
            or its meta cannot be copied (`families._BrokenValue`).
        TypeError: the result cannot be read so.
    """
    from .claim_families import split_probe_result
    verdict, checked, cx, established, meta = split_probe_result(result)
    if closed and (not isinstance(verdict, str)
                   or verdict not in _FAMILY_PROBE_VERDICTS):
        raise families._BrokenValue(f"a family probe returned verdict {verdict!r}, "  # :draft
                                    f"outside {sorted(_FAMILY_PROBE_VERDICTS)}")
    copied = _copied_meta(meta) if meta else {}
    if verdict == "falsified" and not cx and families._IN_CHECK.get():
        from .corroboration import NO_WITNESS
        return ("unknown", checked, None, None,
                {**copied, "mathema.corroboration": "uncorroborated",
                 "mathema.corroboration_reason": NO_WITNESS})
    if verdict == "falsified" and families._IN_CHECK.get():
        from .corroboration import unrun_witness_meta, witness_was_run
        if not witness_was_run(copied, by_core):
            ran, why = rerun(cx) if rerun is not None else (None, None)
            if ran is not None:
                kept = {k: v for k, v in copied.items()
                        if k not in ("mathema.witness_executed",
                                     "mathema.corroboration")}
                return verdict, checked, cx, established, {**kept, **ran}
            said = (f"the family's counterexample ({cx}) was not run"  # :draft
                    + (f" ({why})" if why else "")
                    + ", and a falsification needs a run of the code that "
                      "shows it")
            return ("unknown", checked, said, None, unrun_witness_meta(copied))
    return verdict, checked, cx, established, copied


def _ran_family_text_witness(fn, facts, target: str, cx: str,
                             domain: dict) -> tuple:
    """A run of a family's text witness through the call, as `(meta,
    why)` (`claim_families._ran_text_witness`)."""
    from .claim_families import _ran_text_witness
    return _ran_text_witness(fn, facts, target, cx, domain)


def _copied_meta(meta: dict) -> dict:
    """Intent:
        A deep copy of a family probe's `meta`.

    Raises:
        ValueError: the copy failed in code that is not mathema's (a
            value with no copy, or whose own `__deepcopy__` raises), as
            `families._BrokenValue`.
        Exception: the copy failed in mathema's own code.
    """
    import copy
    try:
        return copy.deepcopy(meta)
    except families._FATAL:
        raise
    except Exception as error:
        if families._innermost_is_core(error):
            raise
        raise families._BrokenValue(f"a family probe's meta cannot be "  # :draft
                                    f"copied: {type(error).__name__}: {error}") from error


def _package_raised_row(cj, raised) -> "Probe":
    """Intent:
        The row of a claim whose adjudication reached a package's code
        that raised: `unknown` when a route raised, `skipped` when the
        package's `can_handle` or `routes()` did, the note naming
        the package, the call and the exception, and never a verdict on
        the claim itself. When the function under check raised while the
        package's code ran it (`by_function`), the row is `unknown` and
        its note says the function raised.
    """
    error = raised.error
    if raised.by_function:
        return Probe(
            cj.name, statement_text(cj.relation, cj.lhs, cj.rhs), "unknown", route=None,
            note=(f"f raised {type(error).__name__} while {raised.package}'s "  # :draft
                  f"claim family ran it: {error}; the claim is not adjudicated"),
            meta={"mathema.surface": cj.source,
                  "mathema.function_raised": {"package": raised.package,  # :draft
                                              "call": raised.call,
                                              "error": type(error).__name__}})
    where = {"can_handle": "its claim family's can_handle()",
             "routes": "its claim family's routes()",
             "suggest_targets": "its claim family's suggest_targets()",
             "route": "a route of its claim family",
             "contract": "what a route of its claim family returned"}.get(
                 raised.call, f"its claim family's {raised.call}")
    return Probe(
        cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
        "unknown" if raised.call in ("route", "contract") else "skipped", route=None,
        note=(f"{raised.package} raised {type(error).__name__} in {where}: "  # :draft
              f"{error}; the claim is not adjudicated"),
        meta={"mathema.surface": cj.source,
              "mathema.package_raised": {"package": raised.package,  # :draft
                                         "call": raised.call,
                                         "error": type(error).__name__}})


def _unrepeatable(row, witness: str):
    """`row`, an is_deterministic row, falsified by a call the check made
    twice with two answers; a proof it contradicts is said to be an
    engine defect."""
    from dataclasses import replace as _replace
    note = "the same call made twice gave two answers"
    if row.verdict == "proven":
        note += ("; this contradicts the proof above it, an engine defect worth "
                 "reporting")
    return _replace(row, verdict="falsified", route="probe", counterexample=witness,
                    note=note, sketch=row.sketch if row.verdict == "proven" else None)


def _stamp_defaults(row, fn, cj) -> None:
    """Records on a policy row or gate the values a library function's
    calls held its unsampled parameters at (`mathema.defaults`), as a
    value claim's row records them."""
    resolved = claim_defaults(fn, cj)
    if resolved:
        row.meta = {**(row.meta or {}), "mathema.defaults": resolved}


def _empty_on_a_scalar(cj, fn, facts) -> bool:
    """Whether a claim asks `is_empty_safe` of a scalar parameter, which
    has no slots to be empty."""
    if getattr(cj, "relation", None) != "is_empty_safe":
        return False
    try:
        facts = facts or _effective_facts(fn, None)
    except Exception:
        return False
    kind = facts.param_kinds.get(cj.lhs)
    return cj.lhs in facts.params and kind in ("scalar", "int")


def _is_under_test(candidate, fn) -> bool:
    """Whether a function a claim binds by name is the function under
    test itself."""
    for c in (candidate, getattr(candidate, "__wrapped__", None)):
        if c is None:
            continue
        if c is fn:
            return True
        if getattr(c, "__module__", None) == getattr(fn, "__module__", None) \
                and getattr(c, "__qualname__", None) == getattr(fn, "__qualname__", 0):
            return True
    return False


def _gate_premise_refusal(cj) -> "str | None":
    """Why `assuming is_missing_safe(f)` (or `is_absent_safe(f)`) is no
    premise, with what to write instead; None when the claim has none."""
    raw = re.sub(r"^\s*assuming\s+", "", (cj.assuming or "").strip())
    for part in _split_top_and(raw) if raw else ():
        gate = re.match(r"^\s*(is_missing_safe|is_absent_safe)\s*\(.*\)\s*$", part)
        if gate is None:
            continue
        param = next((p for p in (cj.domain or {}) if p.isidentifier()), "x")
        if gate.group(1) == "is_missing_safe":
            from ._missing_words import options
            return (f"assuming {part.strip()} is not a premise: a value claim is never "
                    f"judged where f returns a missing value, so the premise would "
                    f"change nothing.\n" + options([
                        f"to keep f from being called with a missing {param}, write "
                        f"in the domain: \\ {{missing}}",
                        f"to state what f does with one as its own claim (propagates, "
                        f"drops or raises), write, for example: missing(f, {param}) "
                        f"propagates"]))
        from ._missing_words import options
        return (f"assuming {part.strip()} is not a premise: a value claim is never "
                f"judged where f returns None, so the premise would change nothing."
                "\n" + options([
                    "to keep f from being called with None, write in the domain: "
                    "\\ {absent}",
                    f"to state what f does when {param} is None as its own claim, "
                    f"write, for example: absent(f, {param}) raises(TypeError)"]))
    return None


def _policy_gate(cj, fn, facts) -> bool:
    """Whether a claim is one of the gates the policy rows decide:
    `is_missing_safe(f)`, `is_absent_safe(f)` or `is_absent_safe(x)`;
    a parameter's `is_missing_safe(x)` stays its family's."""
    relation = getattr(cj, "relation", None)
    if relation == "is_absent_safe":
        return True
    if relation != "is_missing_safe":
        return False
    try:
        params = (facts or _effective_facts(fn, None)).params
    except Exception:
        return False
    return cj.lhs not in params


def _compared_by_equality(cj) -> bool:
    """Intent:
        Whether a side of a comparison holds strings or booleans, which
        `probing.values_agree` compares by equality whatever the
        tolerance: a string or boolean constant, a parameter bound to a
        finite set of them, or a column of one read by attribute or by
        item (`df.side`, `df["side"]`) whose binding is such a set.
    """
    domain = getattr(cj, "domain", None) or {}

    def strings_or_booleans(text: str) -> bool:
        try:
            node = ast.parse(text.strip(), mode="eval").body
        except SyntaxError:
            return False
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (str, bool))
        key = None
        if isinstance(node, ast.Name):
            key = node.id
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            key = f"{node.value.id}.{node.attr}"
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
                and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            key = f"{node.value.id}.{node.slice.value}"
        return key is not None and _set_element(domain.get(key)) is not None
    return strings_or_booleans(cj.lhs) or strings_or_booleans(cj.rhs)


def _approx_reading(cj) -> "str | None":
    """How the record reads a `~=` claim, or None for any other: "read
    as abs(f(x) - x) <= ε, ε = 1e-9 (the default)", ε the declared
    tolerance when there is one; under a tolerance kind, the bound it
    states and the kind as written ("read as abs(f(x) - x) <= 1e-7 *
    max(abs(f(x)), abs(x)), the tolerance {rel: 1e-7} (declared)"); a
    side holding strings or booleans (`_compared_by_equality`) is read
    as compared by equality, element by element."""
    if cj.relation != "~=" or cj.links or not cj.lhs or not cj.rhs:
        return None
    if _compared_by_equality(cj):
        return (f"read as {cj.lhs.strip()} == {cj.rhs.strip()} element by "
                f"element, strings and booleans compared by equality (a "
                f"tolerance does not apply to them)")
    eps, why = ((cj.tolerance, "declared") if cj.tolerance is not None
                else (1e-9, "the default"))
    rhs = cj.rhs.strip()
    try:
        node = ast.parse(rhs, mode="eval").body
        bare = isinstance(node, (ast.Name, ast.Call, ast.Constant,
                                 ast.Subscript, ast.Attribute))
    except SyntaxError:
        bare = False
    if not bare:
        rhs = f"({rhs})"
    if isinstance(eps, ToleranceKind):
        return (f"read as {eps.reading(cj.lhs.strip(), rhs)}, the "
                f"tolerance {eps.text()} ({why})")
    mantissa, _, exponent = f"{eps:g}".partition("e")
    text = f"{mantissa}e{int(exponent)}" if exponent else mantissa
    return (f"read as abs({cj.lhs.strip()} - {rhs}) <= ε, ε = {text} "
            f"({why})")


def _check_conjectures(fn, conjectures: list[Conjecture],
                       domain: dict | None = None, trials: int | None = None,
                       trials_scale: float = 1.0, facts=None,
                       extensive: bool = False,
                       known_premises: dict | None = None,
                       float_companions: bool = False,
                       pseudo_infinity=None) -> list[Probe]:
    """Intent:
        `check_conjectures`' adjudication, under the bar reading it
        sets.
    """
    from .compendium import ensure_bundled
    from .records import resolve_pseudo_infinity
    ensure_bundled()
    # the function and project levels, validated before any claim runs
    # so a bad value refuses the whole call
    resolve_pseudo_infinity(None, pseudo_infinity)
    facts = _receiver_params_bound(fn, _effective_facts(fn, facts),
                                   conjectures)
    kinds = {p: facts.param_kinds.get(p, "unknown") for p in facts.params}
    # an enforce_domain() guard is the function's domain: a parameter the
    # caller's domain leaves open ranges over what the guard admits
    domain = {**(getattr(fn, "__mathema_enforced_domain__", None) or {}),
              **(domain or {})}
    # the exact same sampling setup probe()'s own remaining structural
    # checks use (seeded RNG, adaptive budget, critical-point hints),
    # computed at most once per call, from the function-level domain,
    # not re-derived per claim, matching probe()'s own established
    # precedent of one sampling decision for the whole call. Lazy,
    # behind _sampling(): a route="derive" claim never reaches the
    # generic probe loop or a family's probe:algorithmic route, so a
    # batch made entirely of those never pays for the critical-point
    # search (_points_for_probe, wall-clock capped but not free) on
    # behalf of a probe attempt that's never made.
    _sampling_cache: list = []

    def _sampling():
        if not _sampling_cache:
            _sampling_cache.append(
                _prepare_sampling(fn, facts, domain, trials, trials_scale, extensive))
        return _sampling_cache[0]

    out: list[Probe] = []
    # each claim's premises resolved in this batch, by name
    rests_on: dict = {}

    def _stamped(probe, cj, canonical=True, written=None, restate=None):
        # one statement, every surface: the row, the display, and the
        # store all carry the canonical ascii text, which re-parses to
        # this claim (sections, quantifier, premise and all). The
        # structured fields beside it are the same claim for machines.
        from .grammar import domain_bound_to_json
        from .spec import canonical_claim_text
        implied, implied_resolution = _implied_bindings(
            cj, fn, {p2: k for p2, k in kinds.items()
                     if p2 not in (cj.domain or {}) and p2 not in domain})
        if cj.domain or implied:
            # the record states each binding completed from the
            # function's annotations, whichever path produced the row,
            # and what a parameter the claim leaves unbound admits
            written = dict(written if written is not None else (cj.domain or {}))
            done = _complete_missing(cj, fn) if cj.domain else ({}, [], None, {})
            completed, resolution = done[0], {**implied_resolution, **done[3]}
            if completed:
                cj = _dc_replace(cj, domain=completed)
            admitted_now = _missing_record({**implied, **(cj.domain or {})})
            ran = (probe.meta or {}).get("mathema.missing") or {}
            if not admitted_now and (ran.get("returned") or ran.get("said")):
                # what f did at a missing input the parameters' own
                # bindings do not admit (a path's) is still said
                admitted_now = {"admitted": {}}
            if admitted_now:
                earlier = (probe.meta or {}).get("mathema.missing") or {}
                merged = {**admitted_now, **earlier,
                          "tried": {**admitted_now.get("tried", {}),
                                    **earlier.get("tried", {})}}
                if not merged["tried"]:
                    merged.pop("tried")
                means = _missing_means(merged.get("admitted") or {}, resolution or {})
                if means:
                    merged["means"] = means
                # who admitted each kind: the type alone, or the author
                origin = {}
                for p2, entry in (merged.get("admitted") or {}).items():
                    kinds_here = (["absent"] if entry.get("absent") else []) + \
                        (["missing"] if entry.get("missing") else [])
                    if kinds_here:
                        origin[p2] = {k: _missing_origin(p2, k, written, resolution or {})
                                      for k in kinds_here}
                if origin:
                    merged["origin"] = origin
                probe.meta = {**(probe.meta or {}), "mathema.missing": merged}
                told = _missing_told(merged, written, resolution or {}, fn)
                # the computation line runs the numbers; what f did at a
                # hole is the policy lines' to say
                computation = probe.name.startswith(f"{cj.name}[")
                if told and not computation and told not in (probe.note or "") \
                        and not (probe.meta or {}).get("mathema.missing_unknown"):
                    probe.note = f"{probe.note or ''}; {told}".lstrip("; ")
        reading = _approx_reading(cj)
        if reading and probe.name == cj.name \
                and reading not in (probe.note or ""):
            probe.note = f"{probe.note or ''}; {reading}".lstrip("; ")
        # a computation row prints the domain its claim prints
        left_out = (probe.meta or {}).get("mathema.listed_left_out") or restate
        if left_out and cj.domain and (restate or not probe.name.startswith(f"{cj.name}[")):
            if canonical and not restate:
                # the row prints the domain without the values left out;
                # the claim as written is kept beside it, so the record
                # still reads as the claim its author wrote
                probe.meta = {**(probe.meta or {}),  # :draft
                              "mathema.statement_as_written":
                                  canonical_claim_text(pins_into_calls(cj, fn))}
            cj = _dc_replace(cj, domain={
                p2: _without_listed(b, left_out[p2]) if p2 in left_out else b
                for p2, b in cj.domain.items()})
        if canonical:
            # the renderer is total over everything claim() accepts, so
            # a failure here is a renderer bug worth a loud crash, never
            # a claim to quietly record under a different spelling; a
            # pin is written in the call
            cj = pins_into_calls(cj, fn)
            try:
                probe.statement = canonical_claim_text(cj)
            except ValueError as error:
                if "integer string conversion" not in str(error):
                    raise
                # Python refuses to write out an integer past its digit
                # limit (`2 ** 100000`): the statement stays as written
                said = ("the claim holds an integer of more digits than Python "
                        "writes out, so the statement is kept as written")  # :draft
                if said not in (probe.note or ""):
                    probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        if cj.domain:
            probe.domain = {p2: domain_bound_to_json(b)
                            for p2, b in cj.domain.items()}
        probe.grammar = cj.grammar
        probe.tolerance = written_tolerance(cj.tolerance)
        languages = _language_meta({**domain, **(cj.domain or {})})
        if languages:
            # what every `L[...]` binding resolved to, on the record,
            # beside any entry a family wrote under the same key (its
            # `return`, say)
            earlier = (probe.meta or {}).get("mathema.language")
            merged = {**earlier, **languages} if isinstance(earlier, dict) else languages
            probe.meta = {**(probe.meta or {}), "mathema.language": merged}
        if cj.domain and not probe.condition:
            # every quantified row carries its region as the ONE
            # canonical rendered condition, real parameter names,
            # grammar-roundtrip guaranteed, human-readable. This is
            # what lets the verified layer repopulate a claim whose
            # declared entry was deleted, region intact (derive rows
            # already carry the proof's own quantifier clause).
            from .domain import render_domain
            # pinned ascii: a record's bytes must not depend on the
            # writer's global unicode preference, display re-renders
            probe.condition = "for " + ", ".join(
                f"{p2} in {render_domain(b, ascii_mode=True)}"
                for p2, b in cj.domain.items())
        resolved = claim_defaults(fn, cj)
        if resolved:
            # the values each library call passed that the claim did not
            # sample, stated in the record and the note
            probe.meta = {**(probe.meta or {}), "mathema.defaults": resolved}
            said = defaults_note(resolved)
            if said not in (probe.note or ""):
                probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        inherited = {p2: b for p2, b in domain.items()
                     if p2 not in (cj.domain or {})}
        if inherited:
            # the parent domain's share of the region this claim was
            # adjudicated over, stated beside the claim's own bindings
            from .domain import render_domain
            meta = dict(probe.meta or {})
            meta["mathema.parent_domain"] = "for " + ", ".join(
                f"{p2} in {render_domain(b, ascii_mode=True)}"
                for p2, b in sorted(inherited.items()))
            probe.meta = meta
        stamp_pinf = pseudo_infinity_stamp(cj, facts, domain)
        if stamp_pinf is not None:
            # the operational infinity bounds a direction of this
            # claim's domain: the value and its level are output (P7, P8)
            probe.meta = {**(probe.meta or {}),
                          "mathema.pseudo_infinity": stamp_pinf}
            probe.condition = pseudo_infinity_condition(
                cj, facts, domain, probe)
        if cj.meta:
            # declared meta (the spec's own extension object, e.g.
            # concepts) passes through under the probe's meta, the
            # probe's own keys winning
            probe.meta = {**cj.meta, **(probe.meta or {})}
            accepted = cj.meta.get("mathema.accepted_spelling")
            if accepted:
                said = (f"{accepted} is an accepted spelling of "
                        f"{families.current_family_name(accepted)}")
                if said not in (probe.note or ""):
                    probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        value_claim = cj.relation not in routes.examine_predicates()
        no_valid_domain = (probe.verdict != "falsified" or value_claim) \
            and _working_domain_empty(fn, facts, cj,
                                      {**domain, **(cj.domain or {})})
        if no_valid_domain:
            # every input f admits is refused by its own guards: there is
            # nothing to judge, and no verdict over nothing; a value
            # claim's witness there is a refused input, not a
            # counterexample
            probe.verdict = "unknown"
            probe.route = None
            probe.sketch = None
            probe.counterexample = None
            probe.stratum = None
            probe.note = ("no valid domain: f's own guards refuse every "
                          "input its annotations and binding admit")
        working = _working_domain_record(fn, facts, cj,
                                         {**domain, **(cj.domain or {})})
        if working and probe.verdict == "falsified" \
                and _refused_by_own_guard(fn, _point_of(probe.counterexample)):
            # the witness is an input f's own guards refuse: the row was
            # judged over its own domain, not the working domain
            working = {}
        if working:
            probe.meta = {**(probe.meta or {}),
                          "mathema.working_domain": working}
            per_param = [f"{p} in {b}" for p, b in working.items()
                         if p != "guards"]
            if per_param:
                said = ("the working domain is " + ", ".join(per_param)
                        + (f": f's own guard raises where "
                           f"{' or '.join(working['guards'])}"
                           if working.get("guards") else
                           ": f's own guard rejects the rest"))
            elif no_valid_domain:
                said = (f"f's own guard raises where "
                        f"{' or '.join(working.get('guards') or [])}")
            else:
                said = (f"the working domain is the domain left by f's "
                        f"guards: f's own guard raises where "
                        f"{' or '.join(working.get('guards') or [])}")
            if said not in (probe.note or ""):
                probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        if cj.source:
            # always stamped, "user" included: with no provenance
            # prose in the note, meta is the one source channel
            meta = dict(probe.meta or {})
            meta.setdefault("mathema.surface", cj.source)
            probe.meta = meta
        from .runtime_types import strong_hints
        for said in strong_hints(facts):
            # a parameter used as a vector with no runtime type named:
            # the row says which runtime type to annotate
            if said not in (probe.note or ""):
                probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        for said in linalg.norm_notes(
                cj, _claim_array_ranks({**domain, **(cj.domain or {})},
                                       fn, facts)):
            # a bare `||x||` names the norm it resolved to, Euclidean
            # for a vector and Frobenius for a matrix
            if said not in (probe.note or ""):
                probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        _stamp_examine_route(probe, cj, fn, facts)
        warnings = _third_party_warnings(cj, fn)
        if warnings:
            probe.meta = {**(probe.meta or {}),
                          "mathema.let_warning": warnings}
            for said in warnings:
                if said not in (probe.note or ""):
                    probe.note = f"{probe.note or ''}; {said}".lstrip("; ")
        return probe

    from .types import matrix_param_names
    _fn_mats = matrix_param_names(fn)
    conjectures = [claim(c) if isinstance(c, str) else c for c in conjectures]
    conjectures = [_resolve_matrix_sugar(c, _fn_mats) for c in conjectures]
    # prerequisites first, whatever order they were written in; the
    # returned list is put back in declaration order at the end, so
    # ordering is an adjudication concern and never a visible one
    declared_order = {id(cj): i for i, cj in enumerate(conjectures)}
    ordered, premise_cycles = _adjudication_order(conjectures)
    duplicate_names = {name for name in
                       (cj.name for cj in conjectures)
                       if [c.name for c in conjectures].count(name) > 1}
    overflow_links = overflow_safe_links(conjectures)
    from .policy import _CLAIM as _policy_claim
    from .policy import OUTSIDE_REMIT as _outside_remit
    adjudicating = _ADJUDICATING.get()
    # the calls a derive:math_only claim makes (a falsifier's draws) are
    # no evidence for a policy row: computation is outside its remit
    outer_remit = _outside_remit.get()
    from ._called_text import forget_realised
    function_facts, function_kinds = facts, kinds
    # the claim in hand when a language or a package raises is the one
    # that gets the row, only at the outermost check of this boundary; a
    # nested check (a correction) lets the raise reach the claim it serves
    owns_boundary = adjudicating is not None and not adjudicating.get("owned")
    if owns_boundary:
        adjudicating["owned"] = True
    for cj in ordered:
        claimed, kept, rewind = cj, len(out), _batch_mark()
        try:
            facts, kinds = function_facts, function_kinds
            _policy_claim.set(cj.name)
            forget_realised()
            _outside_remit.set(outer_remit or cj.route == MATH_ONLY_ROUTE)
            if adjudicating is not None:
                adjudicating["cj"] = cj
            if overflow_links and not cj.overflow_safe \
                    and "is_defined" in (region_row_kind(cj.name),
                                         cj.relation):
                cj = _dc_replace(cj, overflow_safe=overflow_links)
            if cj.resolved_pseudo_infinity is None:
                # the working copy carries the operational infinity that
                # applies to this claim's computation; a claim synthesized
                # from an outer one (a chain link, a roll-up child) arrives
                # already resolved
                cj = _dc_replace(cj, resolved_pseudo_infinity=
                                 resolve_pseudo_infinity(cj.pseudo_infinity,
                                                         pseudo_infinity))
            math_only = cj.route == MATH_ONLY_ROUTE
            if math_only:
                # the opt-out adjudicates exactly as a derive claim; only the
                # companion it would spawn is withheld
                cj = _dc_replace(cj, route="derive")
            undrawn = _undrawable_drawn(cj, fn, facts, domain)
            if undrawn is not None:
                out.append(_stamped(Probe(
                    cj.name, _chain_statement(cj) if cj.links else
                    statement_text(cj.relation, cj.lhs, cj.rhs),
                    "skipped", route="probe", note=undrawn,
                    meta={"mathema.probe_gap": "input-synthesis"}), cj))
                continue
            gate_premise = _gate_premise_refusal(cj)
            if cj.links and gate_premise is not None:
                # a gate written as a premise is refused once for the claim,
                # never once per link
                out.append(_stamped(Probe(cj.name, statement_text(cj.relation, cj.lhs, cj.rhs),
                                          "skipped:misspecified", route=None,
                                          note=gate_premise), cj))
                continue
            if cj.links and region_row_kind(cj.name) is None:
                # a chained comparison is the conjunction of its links: run
                # each link through the full ordinary adjudication (same
                # domain/funcs/assuming/route) and fold, so no proof path is
                # duplicated; the exact combination rule tuple claims use
                chained, companion = _adjudicate_chain(
                    cj, fn, facts, domain, trials, trials_scale, extensive,
                    float_companions=(float_companions and not math_only
                                      and cj.route in ("derive", "best")))
                if math_only and chained.verdict == "proven":
                    chained.meta = {**(chained.meta or {}),
                                    "mathema.float_companion":
                                        "none (derive:math_only)"}
                # the links bound the chain's call names; one bound to the
                # function under test is f, with nothing to `let`
                cj.under_test = cj.under_test | {n for n, v in cj.funcs.items()
                                                 if v != n and _is_under_test(v, fn)}
                lines = (chained.meta or {}).pop("mathema.chain_lines", None) or []
                out.append(_stamped(chained, cj))
                if companion is not None:
                    _emit_companion(out, _stamped(companion, cj), cj.name)
                out.extend(lines)
                continue
            if (cj.relation in routes.safety_predicates() and cj.lhs == "f"
                    and "f" not in facts.params
                    and not families._attribute(families.families().get(cj.relation),
                                                "whole_function", False)):
                # the function-wide spelling: the predicate over f is the
                # conjunction of the predicate over every numeric parameter
                # (a family that examines the whole function at once, the
                # computation roll-up, adjudicates `f` itself below)
                out.append(_stamped(_adjudicate_function_wide_safety(
                    cj, fn, facts, domain, trials, trials_scale, extensive), cj))
                continue
            statement = statement_text(cj.relation, cj.lhs, cj.rhs)
            if cj.negated:
                statement = f"not {statement.strip()}"
            # no provenance prose: the source rides
            # meta["mathema.surface"] (and the compact rows' own
            # source field), and verdicts are always mathema's own, the
            # note carries only claim-specific substance
            note = _bind_scope_functions(cj, fn).lstrip("; ")
            reach = _system_reach(cj)
            if reach is not None:
                out.append(_stamped(Probe(
                    cj.name, statement, "skipped:misspecified", route=None,
                    note=f"{note}; {reach}".lstrip("; ")), cj))
                continue
            # an explicit route that can't evaluate this claim's forms
            # (probe asked to differentiate/integrate, ...) skips up front,
            # with the reason in the sketch, never mis-adjudicated or
            # reported as an "unresolved bound function"
            unsupported = routes.unsupported_forms(cj.route, cj)
            if unsupported == ["d"] and cj.route == "probe" \
                    and _derivative_family_decides(cj, fn, facts):
                # a derivative-sign statement the probe decides with the
                # family's own technique
                unsupported = []
            other_spelling = (_derivative_outside_the_family_forms(cj, facts)
                              if unsupported == ["d"] and cj.route == "probe"
                              else None)
            if other_spelling is not None:
                out.append(_stamped(Probe(
                    cj.name, statement, "skipped", route=None, note=note,
                    sketch=f"not implemented on the probe route: d outside the "
                           f"shape claims' spellings; {other_spelling}"), cj))
                continue
            if unsupported:
                out.append(_stamped(Probe(
                    cj.name, statement, "skipped", route=None, note=note,
                    sketch=f"not implemented on the {cj.route} route: "
                           f"{', '.join(unsupported)}, the {cj.route} route's "
                           f"vocabulary does not evaluate these forms"), cj))
                continue
            shadowed = _shadowed_constants(cj.lhs, cj.rhs, set(facts.params))
            if shadowed:
                note += (f"; {', '.join(shadowed)} read as the parameter"
                         f"{'s' if len(shadowed) > 1 else ''}, not the math "
                         f"constant, "
                         + ", ".join(_CONSTANT_SPELLINGS[c] for c in shadowed))
            assumption = _interpret_assumption(cj, conjectures)
            if isinstance(assumption, Probe):
                out.append(_stamped(assumption, cj))
                continue
            verdict_cap = None
            defined_mode = False
            discharged: list = []
            premise_structures: dict = {}
            if assumption is not None and assumption[0] == "structure":
                # a matrix-structure premise narrows synthesis (and, on the
                # derive route, becomes a sympy assumption); it is not a
                # region, so it does not touch the domain box
                _kind, display, premise_structures = assumption
                statement = f"assuming {display}, {statement}"
                cj = _dc_replace(cj, assuming=f"assuming {display}")
                assumption = None
            if assumption is not None and assumption[0] in ("defined",
                                                             "defined-pinned"):
                expansion = _defined_expansion(fn, facts, cj)
                if assumption[0] == "defined-pinned":
                    pinned = assumption[2]
                    if _region_texts_agree(pinned, expansion):
                        # the pin still describes the code: keep its exact
                        # spelling, so the record stays byte-stable
                        expansion = pinned
                    else:
                        note += (f"; the pinned definedness region "
                                 f"({pinned}) no longer matches the code; "
                                 f"recomputed as "
                                 f"({expansion or 'no raise regions'})")
                premise = (f"assuming f is defined --> {expansion}"
                           if expansion else "assuming f is defined")
                statement = f"{premise}, {statement}"
                cj = _dc_replace(cj, assuming=premise)
                assumption = None
                defined_mode = True
            elif assumption is not None and assumption[0] == "verdict":
                _kind, display, refs, lemmas = assumption
                statement = f"assuming {display}, {statement}"
                cj = _dc_replace(cj, assuming=f"assuming {display}")
                ref_name = refs[0][0]
                # a reference the caller places in a premise cycle across
                # functions is reported as a cycle like a sibling one
                cycled = [name for name, _ in refs
                          if isinstance((known_premises or {}).get(name), dict)
                          and known_premises[name].get("cycle")]
                if cycled:
                    ref_name = cycled[0]
                if cj.name in premise_cycles or cycled:
                    out.append(_stamped(Probe(
                        cj.name, statement, "skipped", route=None,
                        note=f"{note}; premise cycle: {cj.name} and "
                             f"{ref_name} rest on each other, so neither can "
                             f"be established first",
                        meta={"mathema.premise": "dependency-cycle"}), cj))
                    continue
                if ref_name in duplicate_names:
                    out.append(_stamped(Probe(
                        cj.name, statement, "unknown", route=None,
                        note=f"{note}; prerequisite {ref_name!r} names more "
                             f"than one claim in this batch, so there is no "
                             f"one verdict to rest on; give them distinct "
                             f"names",
                        meta={"mathema.premise": "ambiguous-reference"}), cj))
                    continue
                in_batch = {name for name, _ in refs
                            if any(p.name == name for p in out)}
                external: dict = {}
                hints: list = []
                ambiguous: list = []
                for name, _wanted in refs:
                    if name in in_batch:
                        continue
                    info = (known_premises or {}).get(name)
                    if isinstance(info, str):
                        hints.append(info)
                    elif isinstance(info, dict) and info.get("verdict"):
                        # resolved outside the batch (a verified row under
                        # another key, or an accepted library-stub row):
                        # the premise is satisfied at that evidence level
                        external[name] = info
                    elif isinstance(info, dict) and info.get("ambiguous"):
                        ambiguous.append((name, info["ambiguous"]))
                    elif isinstance(info, dict) and info.get("hint"):
                        hints.append(info["hint"])
                if ambiguous:
                    name, keys = ambiguous[0]
                    out.append(_stamped(Probe(
                        cj.name, statement, "unknown", route=None,
                        note=f"{note}; prerequisite {name!r} matches claims "
                             f"under {', '.join(keys)}; qualify it "
                             f"({keys[0]}.{name})",
                        meta={"mathema.premise": "ambiguous-reference"}), cj))
                    continue
                missing = [name for name, _ in refs
                           if name not in in_batch and name not in external]
                if missing:
                    named = ", ".join(repr(m) for m in missing)
                    hint = ("; " + "; ".join(hints)) if hints else ""
                    out.append(_stamped(Probe(
                        cj.name, statement, "unknown", route=None,
                        note=f"{note}; prerequisite {named} is not a claim "
                             f"in this batch, nothing to rest this claim on"
                             f"{hint}",
                        meta={"mathema.premise": "missing-prerequisite"}), cj))
                    continue
                resolved = [(name, wanted,
                             next(p for p in out if p.name == name))
                            for name, wanted in refs if name in in_batch]
                rests_on[cj.name] = [name for name, _w, _ref in resolved
                                     if name in in_batch]
                resolved += [
                    (name, wanted,
                     Probe(name, name, external[name]["verdict"],
                           route=external[name].get("route"),
                           note=external[name].get("provenance", "")))
                    for name, wanted in refs if name in external]
                # a row decided on a route ending `:within_float64` holds,
                # and still answers `is proven`: what rests on it is capped
                # to holds below, with the reason in its note
                unmet = [(name, wanted, ref) for name, wanted, ref in resolved
                         if not (ref.verdict == "proven"
                                 or (ref.verdict == "holds"
                                     and (getattr(ref, "route", None) or "")
                                     .endswith(":within_float64"))
                                 if wanted == "proven"
                                 else ref.verdict in ("proven", "holds"))]
                if unmet:
                    name, wanted, ref = unmet[0]
                    out.append(_stamped(Probe(
                        cj.name, statement, "unknown", route=None,
                        note=f"{note}; prerequisite {name} is "
                             f"{ref.verdict}, not {wanted}, nothing to rest "
                             f"this claim on",
                        meta={"mathema.premise": "unmet-prerequisite"}), cj))
                    continue
                # the weakest lemma bounds the conclusion; an external
                # premise is named by its provenance so the cap says whose
                # word it rests on
                # a row decided within float64 caps what rests on it
                # at float64, and at holds where that row holds
                on_float64 = [(name, ref) for name, _, ref in resolved
                              if (getattr(ref, "route", None) or "")
                              .endswith(":within_float64")]
                within = [(external[name].get("provenance", name)
                           if name in external else name)
                          for name, ref in on_float64]
                within_held = any(ref.verdict == "holds" for _n, ref in on_float64)
                empirical = [
                    (external[name].get("provenance", name)
                     if name in external else name)
                    for name, _, ref in resolved if ref.verdict == "holds"
                    and not (getattr(ref, "route", None) or "")
                    .endswith(":within_float64")]
                if empirical:
                    verdict_cap = ("holds", ", ".join(empirical))
                elif within:
                    # a proof capped at float64 caps what rests on it
                    verdict_cap = ("within_float64:holds" if within_held
                                   else "within_float64", ", ".join(within))
                discharged = lemmas
                assumption = None
            elif assumption is not None:
                statement = f"assuming {assumption[1]}, {statement}"
                cj = _dc_replace(cj, assuming=f"assuming {assumption[1]}")
                if len(assumption) > 3:
                    # structure conjuncts beside the relations
                    premise_structures = assumption[3]
            validated = _validate_claim(cj, statement, note, facts, domain, fn=fn)
            if isinstance(validated, Probe):
                # a claim in another grammar is still the claim written,
                # `let` sections and bound functions included, so its row
                # keeps the canonical text and re-reads as the same claim;
                # any other rejected claim has no canonical form (it was
                # never a claim), so its record keeps what was written
                # a skipped claim's record states it whole, quantifier
                # included, so it reads back as the claim that was written;
                # text that was never a claim (an unknown relation) keeps
                # what was written
                out.append(_stamped(validated, cj, canonical=_renders(cj)))
                continue
            ctx = validated
            ctx.bound_as_values = tuple(_bound_as_values(fn, facts, ctx.cj_domain))
            if ctx.bound_as_values:
                # every route that runs the code calls f with these values
                facts = _dc_replace(facts, param_kinds={
                    **facts.param_kinds,
                    **{p: "unknown" for p in ctx.bound_as_values}})
                kinds = {**kinds, **{p: "unknown" for p in ctx.bound_as_values}}
            written_domain = {p: b for p, b in (ctx.record_domain or {}).items()
                              if p not in ctx.implied}
            cj_record = _dc_replace(cj, domain=written_domain) if written_domain else cj
            if assumption is not None:
                ctx.assumption = assumption[2]
                ctx.assumption_display = assumption[1]
            elif discharged:
                # what the lemmas establish is available to this proof, not
                # just the fact that they were established
                lent = _lemma_conjuncts(discharged, cj, ctx.cj_domain)
                if lent:
                    ctx.assumption = lent
                    ctx.assumption_display = ", ".join(
                        f"{r.lhs} {r.relation} {r.rhs}" for r in lent)
            ctx.assume_defined = defined_mode
            ctx.exclude_own_guards = (not defined_mode and
                                      _reads_working_domain(fn, facts, cj, domain))
            ctx.premise_structures = premise_structures
            ctx.companion_mode = (
                "math_only" if math_only else
                "spawn" if (float_companions or _writes_an_end_no_double_holds(
                    ctx.cj_domain)) and cj.route in ("derive", "best")
                else None)
            ctx.companion_budget = cj.trials if cj.trials is not None else trials
            _corrections.forget_miss()

            def _adjudicate_correction(text, cj=cj):
                offered = claim(text, name=cj.name, route=cj.route, funcs=cj.funcs,
                                tolerance=cj.tolerance)
                # the correction is adjudicated as its own claim; the claim in
                # hand is still the one a package's raise is laid on after it
                holder = _ADJUDICATING.get()
                in_hand = holder["cj"] if holder is not None else None
                try:
                    rows = _check_conjectures(fn, [offered], domain=domain,
                                              trials=trials, trials_scale=trials_scale,
                                              facts=facts)
                finally:
                    if holder is not None:
                        holder["cj"] = in_hand
                return next(p.verdict for p in rows if p.name == offered.name)

            def stamp(probe, _cap=None):
                # `condition` is rendered text that gets read back,
                # docsync compares a verified row by feeding
                # f"{condition}, {statement}" through the claim grammar,
                # so it may only ever hold what the grammar accepts. An
                # assumed region reaches it the way a declared one does:
                # the premise narrows the quantified interval itself
                # (symbolic._prove._tighten_domain_by_assumption), and the
                # premise text rides in the statement.
                probe = _stamped(probe, cj_record, written=cj.domain or {})
                if _cap and classify_verdict(probe.verdict) == "proven":
                    # a claim can be no better established than what it
                    # rests on: resting a proof on a lemma that is itself
                    # only empirically supported makes this evidence too,
                    # whichever route reached it. Stated in the note and in
                    # meta, never applied silently.
                    capped_to, ref_name = _cap
                    if capped_to.startswith("within_float64"):
                        if capped_to.endswith(":holds"):
                            # what rests on a float64 sweep met only within
                            # the allowance holds too
                            probe.verdict = "holds"
                        if not (probe.route or "").endswith(":within_float64"):
                            probe.route = f"{probe.route or 'derive'}:within_float64"
                            probe.note = (f"{probe.note}; rests on {ref_name}, "
                                          f"whose proof is capped at "
                                          f"within_float64 (every point run in "
                                          f"float64), so this proof is capped "
                                          f"there too").lstrip("; ")
                            probe.meta = {**(probe.meta or {}),
                                          "mathema.capped_by": ref_name}
                    else:
                        probe.verdict = capped_to
                        probe.note = (f"{probe.note}; rests on {ref_name}, whose "
                                      f"own evidence is empirical (holds), capped "
                                      f"to {capped_to}").lstrip("; ")
                        probe.meta = {**(probe.meta or {}),
                                      "mathema.capped_by": ref_name}
                return _corrections.with_corrections(probe, cj, _adjudicate_correction)
            if cj.route not in ("derive", "best", "probe", "examine"):
                out.append(_stamped(Probe(
                    cj.name, statement, "skipped", route=None,
                    note=f"unknown route {cj.route!r}"), cj_record))
                continue
            _kept, call_pins, pin_problem = call_defaults(fn, cj)
            if pin_problem is not None:
                out.append(stamp(Probe(
                    cj.name, statement, "skipped:misspecified", route=None,
                    note=f"{ctx.note}; {pin_problem}")))
                continue
            sizes_conflict = _fixed_size_conflict(fn, facts, ctx.cj_domain)
            if sizes_conflict is not None:
                # the bindings fix one shared dimension to two sizes: no
                # value satisfies the claim's own domain, on any route
                out.append(stamp(Probe(
                    cj.name, statement, "skipped:misspecified", route=None,
                    note=f"{ctx.note}; {sizes_conflict}",
                    meta={"mathema.invalid_conjecture": True,
                          "mathema.premise": "dimension-conflict"})))
                continue
            # the family is resolved for every concrete route: the derive
            # stage reads its derive half, and the probe stage reads its
            # probe:algorithmic half, a plain route="probe" claim on a
            # family-owned name reaches the family's own empirical
            # technique rather than the generic sampling loop
            ctx.family = _claim_family(cj, fn, facts)
            refused_at = _named_point_refused(ctx, fn, facts, statement)
            if refused_at is not None:
                out.append(stamp(refused_at))
                continue
            from . import _premises
            from .types import shapes_from_signature
            not_read = _premises.pinned_container_words(
                ctx.assumption, kinds, ctx.cj_domain,
                frozenset(shapes_from_signature(fn)))
            if not_read is not None:
                out.append(stamp(Probe(cj.name, statement, "unknown", route=None,
                                       note=not_read)))
                continue
            emptied = _empty_premise_parameter(ctx, facts)
            clash = None if emptied is not None else _fixed_dim_clash(ctx)
            if clash is not None:
                # a literal dimension in the binding and a premise on the same
                # dimension that refuses it: the same vacuous premise, naming
                # both
                emptied, premise_text, axis_words = clash
                out.append(stamp(Probe(
                    cj.name, statement, "skipped", route=None,
                    note=f"{ctx.note}; the premise ({premise_text}) admits no "
                         f"value of {emptied} in its declared domain "
                         f"{_shapes.domain_text(ctx.cj_domain[emptied])}: "
                         f"{emptied} {axis_words} by its binding, so the "
                         f"claim quantifies over nothing and is vacuous; "
                         f"state a premise the binding can satisfy",
                    meta={"mathema.empty_premise": emptied})))
                continue
            if emptied is not None:
                out.append(stamp(Probe(
                    cj.name, statement, "skipped", route=None,
                    note=f"{ctx.note}; the premise ({ctx.assumption_display}) "
                         f"admits no value of {emptied} in its declared "
                         f"domain, so the claim quantifies over nothing and "
                         f"is vacuous; state a premise the domain can "
                         f"satisfy",
                    meta={"mathema.empty_premise": emptied})))
                continue
            if cj.relation == "=:=":
                # function equivalence has its own ladder (form hash ->
                # symbolic difference -> code-vs-code sampling); neither
                # generic stage applies. A mathematics line derive decided
                # comes with its computation row, `<name>[float]`
                main, computation = _adjudicate_equivalence(ctx, fn, facts)
                main = stamp(main)
                out.append(main)
                if computation is not None:
                    _emit_companion(out, _stamped(computation, cj_record,
                                                  written=cj.domain or {}),
                                    main.name)
                continue
            if families._attribute(ctx.family, "examined_only", False) and not (
                    cj.relation == families._attribute(ctx.family, "_base_name")
                    or (cj.relation == "==" and (cj.lhs or "").replace(" ", "")
                        == (cj.rhs or "").replace(" ", ""))):
                # a claim that shares the family's name and states something
                # else is an ordinary claim
                ctx.family = None
            if families._attribute(ctx.family, "examined_only", False):
                # decided by examining the source, on every route: nothing
                # about this family runs the function
                out.append(stamp(_adjudicate_examined(ctx, fn, facts),
                                 _cap=verdict_cap))
                continue
            # a pin the claim writes in every call to f is part of the call
            # derive reads; only a pin no call writes (`let p be v`) is not
            written = _pins_in_calls(cj)
            unread_pins = {p: v for p, v in call_pins.items() if p not in written}
            unresolved = _unresolved_bound_names(cj, ctx.family)
            if unresolved:
                out.append(stamp(_unresolved_bound_probe(ctx, fn, unresolved),
                                 _cap=verdict_cap))
                continue
            grounded = (None if unread_pins or ctx.family is not None
                        or ctx.assumption else _ground_proof_of(ctx, fn, facts))
            if grounded is not None and (grounded.status == "disproven"
                                         or cj.route == "probe"):
                # a ground claim is decided at its own call: a failure there
                # is the falsification, its call the witness
                out.append(stamp(_ground_probe(ctx, grounded, cj.route),
                                 _cap=verdict_cap))
                continue
            from .probing import LanguageDrawFailed
            try:
                if unread_pins:
                    # the derive route reads the call the claim writes, never a
                    # pinned parameter it does not pass, so a pinned claim is
                    # adjudicated by execution
                    ctx.derive_undecided = Probe(
                        cj.name, statement, "unknown", route="derive",
                        note=f"{ctx.note}; the derive route does not model the "
                             f"pinned parameter(s) {', '.join(sorted(unread_pins))}",
                        meta={"mathema.derive_status": "unsupported"})
                elif cj.route in ("derive", "best", "examine"):
                    # route="best" IS the cascade: its derive attempt engages
                    # the extensive ladder inside the same try_prove call (the
                    # fast attempt runs once; the ladder only starts where it
                    # left off), so nothing is ever re-derived on the way down.
                    # "examine" cascades the same way: structural half first,
                    # empirical half when structure can't establish the fact.
                    derived = _adjudicate_derive(
                        ctx, fn, facts,
                        extensive or cj.route in ("best", "examine"))
                    if grounded is not None and (derived is None
                                                 or derived.verdict not in
                                                 ("proven", "falsified")):
                        # a ground claim that holds at its own call and no
                        # symbolic proof covers: the call decides it
                        ctx.companion = None
                        grounded_row = _ground_probe(ctx, grounded, cj.route,
                                                     facts)
                        out.append(stamp(grounded_row, _cap=verdict_cap))
                        if ctx.companion is not None:
                            # the call holds read exactly where its
                            # computation fails: the computation line
                            _emit_companion(out, _stamped(
                                ctx.companion, cj_record,
                                written=cj.domain or {}), grounded_row.name)
                        continue
                    if derived is not None:
                        derived, lines = _with_empty_input_lines(
                            derived, ctx, fn, facts, float_companions,
                            conjectures)
                        out.append(stamp(derived, _cap=verdict_cap))
                        unavailable = _unavailable_runtime_types(facts,
                                                                 ctx.cj_domain)
                        if ctx.companion is not None and unavailable:
                            ctx.companion = _dc_replace(
                                ctx.companion, verdict="skipped",
                                counterexample=None,
                                note=_not_run_words(unavailable),
                                meta={**(ctx.companion.meta or {}),
                                      "mathema.probe_gap": "input-synthesis"})
                        if ctx.companion is not None:
                            _emit_companion(out, _stamped(
                                ctx.companion, cj_record, written=cj.domain or {},
                                restate=(derived.meta or {}).get("mathema.listed_left_out")),
                                derived.name)
                        if float_companions:
                            out.extend(_stamped(line, cj, canonical=False) for line in lines)
                        continue
                # the derive stage couldn't settle it: fall through to the
                # probe stage, same as an ordinary probe claim. On route
                # "derive" the probe is a falsifier only: its executed
                # counterexample falsifies, and anything else leaves the
                # claim unknown with derive's reason (`_derive_alone`).
                unavailable = _unavailable_runtime_types(facts, ctx.cj_domain)
                if unavailable:
                    undecided = ctx.derive_undecided
                    reason = (undecided.note if undecided is not None
                              else ctx.note) or ""
                    out.append(stamp(Probe(
                        cj.name, ctx.statement, "skipped", route=None,
                        note=f"{reason}; {_not_run_words(unavailable)}".lstrip("; "),
                        meta={"mathema.probe_gap": "input-synthesis"}),
                        _cap=verdict_cap))
                    continue
                from .runtime_types._receivers import ReceiverRefused
                import copy
                stashed = copy.deepcopy(ctx.derive_undecided)
                raw = None
                try:
                    raw = _adjudicate_probe(ctx, fn, facts, kinds, _sampling)
                    probed = _arbitrate_empirical_fallback(raw, ctx)
                    if probed.verdict == "unknown":
                        probed = _listed_result_not_admitted(ctx, fn, facts) or probed
                    if probed.verdict == "holds":
                        probed = _probe_with_listed_sentinels(
                            probed, _listed_sentinels_fail(
                                ctx, fn, facts, ctx.cj_domain, _bound_callables(ctx.cj),
                                [(a.lhs, a.relation, a.rhs) for a in ctx.assumption or []],
                                ctx.statement, ctx.note))
                except ReceiverRefused as refused:
                    probed = Probe(cj.name, ctx.statement, "skipped", route="probe",
                                   note=f"{ctx.note}; no evaluable inputs: "
                                        f"{refused}".lstrip("; "),
                                   meta={"mathema.probe_gap": "input-synthesis"})
                # a miss of derive's reconstruction falsifies, on every route,
                # only where the code run at its point fails the claim exactly
                not_a_witness = (
                    _lifted_miss_unexecuted(ctx, fn, facts, probed)
                    if probed.verdict == "falsified"
                    and probed.route == "probe:lifted_numeric" else None)
                # a negation proven at an executed point is a witness, as a
                # falsification is
                witnessed = probed.verdict == "falsified" or (
                    cj.negated and probed.verdict == "proven"
                    and (probed.route or "").startswith("probe"))
                if not_a_witness is not None or (cj.route == "derive"
                                                 and not witnessed):
                    ctx.derive_undecided = stashed
                    probed = _derive_alone(ctx, raw if raw is not None else probed,
                                           not_a_witness=not_a_witness)

                def probed_with(bound, cj=cj):
                    # the claim on the probe route under `let |inf| be bound`:
                    # its one line is the computation
                    again = check_conjectures(
                        fn, [_dc_replace(_with_infinity(cj, bound), route="probe")],
                        domain=domain, trials=trials,
                        trials_downscale=trials_scale, facts=facts,
                        extensive=extensive, known_premises=known_premises)
                    return next((p.verdict for p in again if p.name == cj.name),
                                None)
                params = list(getattr(facts, "params", None) or ())
                if probed.verdict == "falsified":
                    # the probe line itself: the claim's mathematics is not
                    # known at its witness beyond what the conditioning read
                    _settle_infinity_offer(probed, probed_with, params,
                                           ctx.cj_domain)
                if ctx.companion is not None \
                        and ctx.companion.verdict == "falsified":
                    # no proof stands behind this line: only the B its
                    # conditioning gives is offered, never one found by search
                    _settle_infinity_offer(ctx.companion, probed_with, params,
                                           ctx.cj_domain)
                written_end = (ctx.companion_mode == "spawn"
                               and _writes_an_end_no_double_holds(ctx.cj_domain))
                if ctx.companion is None and probed.verdict == "holds" \
                        and (_stands_in_for_derive(ctx) or written_end):
                    # the probe stood in for derive on the mathematics: the
                    # computation line runs the corners a proof's companion
                    # would, and is kept where it falsifies (the stand-in's
                    # own draws already say where the computation held)
                    _spawn_float_companion(
                        ctx, probed, fn, facts, _bound_funcs_of(cj),
                        [(a.lhs, a.relation, a.rhs) for a in ctx.assumption or ()])
                    if (ctx.companion is None
                            or ctx.companion.verdict != "falsified") \
                            and not written_end:
                        # a written end no double holds reports its
                        # computation line whatever it finds
                        ctx.companion = None
                        probed.meta.pop("mathema.float_companion", None)
                if ctx.guard_refused:
                    refused = (f"{ctx.guard_refused} draw"
                               f"{'s' if ctx.guard_refused != 1 else ''} refused "
                               f"by f's own guard, outside the working domain")
                    probed.note = f"{probed.note or ''}; {refused}".lstrip("; ")
                    probed.meta = {**(probed.meta or {}),
                                   "mathema.guard_refused": ctx.guard_refused}
                if ctx.path_no_value:
                    outside = (f"{ctx.path_no_value} draw"
                               f"{'s' if ctx.path_no_value != 1 else ''} outside "
                               f"the binding: the path has no value")
                    probed.note = f"{probed.note or ''}; {outside}".lstrip("; ")
                    probed.meta = {**(probed.meta or {}),
                                   "mathema.path_no_value": ctx.path_no_value}
                probed, lines = _with_empty_input_lines(probed, ctx, fn, facts,
                                                        float_companions,
                                                        conjectures)
                out.append(stamp(probed, _cap=verdict_cap))
                if ctx.companion is not None:
                    companion = _stamped(ctx.companion, cj_record,
                                         written=cj.domain or {})
                    _fold_stand_in_draws(probed, companion)
                    _emit_companion(out, companion, probed.name)
                if float_companions:
                    out.extend(_stamped(line, cj, canonical=False) for line in lines)
            except LanguageDrawFailed as e:
                # the language produced no member to evaluate the claim at
                out.append(stamp(Probe(
                    cj.name, statement, "skipped", route=None,
                    note=f"{ctx.note}; {e}",
                    meta={"mathema.probe_gap": "input-synthesis"})))
        except TimeoutError:
            raise
        except families._PackageRaised as raised:
            if not owns_boundary:
                raise
            rewind()
            del out[kept:]
            out.append(_package_raised_row(claimed, raised))
        except Exception as exc:
            hook = _language_hook_failure(exc) if owns_boundary else None
            if hook is None:
                raise
            rewind()
            del out[kept:]
            out.append(_language_raised_row(claimed, hook, exc))
    _split_through_premises(out, rests_on, [c.name for c in conjectures])
    out.sort(key=lambda p: _emit_position(p, conjectures, declared_order))
    return out


def _computation_cause(out: list, name: str, inherited: dict) -> "str | None":
    """Intent:
        Why the claim `name`'s computation line is not a pass while its
        own row is not falsified: its root cause, the claim it inherited
        one from (`inherited`), else its own computation line
        `<name>[float]` where that is falsified or unknown. None when
        its computation line passes, or its own row fails (a premise
        whose own row fails leaves what rests on it unmet already).
    """
    main = next((p for p in out if p.name == name
                 and not (p.meta or {}).get("mathema.companion_of")), None)
    if main is None or main.verdict in ("falsified", "unknown", "skipped") \
            and not str(main.route or "").startswith("probe"):
        return inherited.get(name)
    if name in inherited:
        return inherited[name]
    for line in out:
        if (line.meta or {}).get("mathema.companion_of") == name \
                and line.verdict in ("falsified", "unknown"):
            return line.name
    return None


def _split_through_premises(out: list, rests_on: dict, order: list) -> None:
    """Intent:
        Split each claim as the premises it rests on are split, through
        every chain: a premise whose computation line is falsified or
        unknown beside an own row that is not falsified, whether its own
        or inherited from a premise of its own, leaves the claim resting
        on it with a computation line at best `unknown`, naming the root
        cause, so the claim reads `unknown`. The claim's mathematics row
        rests on the premise's and keeps its verdict; a claim decided on
        the probe route has its own row as its computation line, which
        reads `unknown`. A computation line of its own that is falsified
        stays falsified.
    """
    inherited: dict = {}
    changed = True
    while changed:
        changed = False
        for name in order:
            if name in inherited or name not in rests_on:
                continue
            causes = []
            for premise in rests_on[name]:
                cause = _computation_cause(out, premise, inherited)
                if cause and cause not in causes:
                    causes.append(cause)
            if causes:
                inherited[name] = ", ".join(causes)
                _split_with_premises(out, name, inherited[name])
                changed = True


def _split_with_premises(out: list, name: str, causes: str) -> None:
    """Intent:
        Give the claim `name` the computation line `_split_through_premises`
        reads for it: `causes`, the root causes, named on a computation
        line at best `unknown`.
    """
    from .gates import FLOAT_FAMILY, companion_name
    main = next((p for p in out if p.name == name
                 and not (p.meta or {}).get("mathema.companion_of")), None)
    if main is None:
        return
    said = (f"rests on {causes}, which is not a pass: the computation "  # :draft
            f"line this claim rests on fails or is undecided, so its own "
            f"is not decided")
    if str(main.route or "").startswith("probe"):
        # on the probe route the claim's own row is its computation line
        if main.verdict != "falsified":
            main.verdict = "unknown"
            main.note = f"{main.note}; {said}".lstrip("; ")
            main.meta = {**(main.meta or {}),
                         "mathema.rests_on_computation": causes}  # :draft
        return
    own = [q for q in out if (q.meta or {}).get("mathema.companion_of") == name]
    for line in own:
        if line.verdict != "falsified":
            line.verdict = "unknown"
            line.note = f"{line.note}; {said}".lstrip("; ")
            line.meta = {**(line.meta or {}),
                         "mathema.rests_on_computation": causes}  # :draft
    if own:
        return
    out.insert(out.index(main) + 1, Probe(
        companion_name(name), main.statement, "unknown", route="probe",
        note=said, meta={"mathema.companion_of": name,
                         "mathema.family": FLOAT_FAMILY,
                         "mathema.rests_on_computation": causes}))  # :draft


# parameter kinds whose values run along a real direction
_DIRECTION_KINDS = frozenset({"scalar", "unknown", "int", *SEQUENCE_KINDS})

def pseudo_infinity_stamp(cj, facts, parent_domain: "dict | None") -> "dict | None":
    """Intent:
        The `mathema.pseudo_infinity` meta a claim's rows carry: the
        resolved operational infinity (`records.operational_infinity`)
        as `{"value", "source"}`, when it bounds an unbounded direction
        of the claim's effective domain (the parent domain overlaid by
        the claim's own bindings, over the function's numeric
        parameters and the claim's free variables); None otherwise
        (P8).
    """
    from .domain import unbounded_directions
    from .records import operational_infinity
    found = operational_infinity(cj)
    if found is None:
        return None
    names = [p for p in facts.params
             if facts.param_kinds.get(p, "unknown") in _DIRECTION_KINDS]
    names += sorted(set(cj.free_vars or ()) - set(names))
    effective = {**(parent_domain or {}), **(cj.domain or {})}
    if not unbounded_directions(names, effective):
        return None
    return found.meta()


def overflow_safe_links(conjectures: list) -> tuple:
    """Intent:
        The `(lhs, relation, rhs)` links of every `is_overflow_safe`
        claim in restriction form among `conjectures` (the function's
        own recorded region where its computation stays in float
        range); () when none states one.
    """
    out: list = []
    for c in conjectures:
        if region_row_kind(c.name) != "is_overflow_safe" \
                or c.relation == "is_overflow_safe" or not c.rhs:
            continue
        out.extend(c.links or [(c.lhs, c.relation, c.rhs)])
    return tuple(out)


def pseudo_infinity_condition(cj, facts, parent_domain: "dict | None",
                              probe) -> "str | None":
    """Intent:
        A computation row's `condition` with the resolved
        pseudo-infinity in front, as the grammar spells it: `let |inf|
        be 1e+06, for x in R`, the row's own condition after the
        binding, or the unbounded directions over R when it has none.
        The row's condition unchanged for a derive row (a proof is over
        the reals, P1) and for a claim-level value, which the statement
        already carries.
    """
    from .domain import unbounded_directions
    from .records import operational_infinity
    found = operational_infinity(cj)
    if (found is None or found.source == "claim"
            or routes.is_proof_route(probe.route)):
        return probe.condition
    rest = probe.condition
    if not rest:
        names = [p for p in facts.params
                 if facts.param_kinds.get(p, "unknown") in _DIRECTION_KINDS]
        names += sorted(set(cj.free_vars or ()) - set(names))
        effective = {**(parent_domain or {}), **(cj.domain or {})}
        rest = "for " + ", ".join(
            f"{p} in R" for p in unbounded_directions(names, effective))
    return f"{found.render()}, {rest}"


def _chain_statement(cj) -> str:
    """The chained comparison's own text (`a <= b <= c`), rebuilt from
    its links, the first link's lhs, then each link's relation and
    rhs. Reparses through split_relation_chain (round trip)."""
    parts = [cj.links[0][0]]
    for lhs, rel, rhs in cj.links:
        parts.append(rel)
        parts.append(rhs)
    return " ".join(parts)


def _conjunction_route(routes: list, default: str) -> str:
    """Intent:
        The route a conjunction reports, from the routes of the parts
        that set its verdict: their shared route when they agree; the
        one subroute when the rest report its plain root (`derive` and
        `derive:extensive` give `derive:extensive`, since the wider
        mechanism was needed to settle the whole); else their shared
        root; `default` when the parts share nothing or report none.
    """
    known = [r for r in routes if r]
    if not known:
        return default
    distinct = set(known)
    if len(distinct) == 1:
        return known[0]
    roots = {r.partition(":")[0] for r in distinct}
    if len(roots) != 1:
        return default
    subroutes = {r for r in distinct if ":" in r}
    return subroutes.pop() if len(subroutes) == 1 else roots.pop()


def _combine_conjunction(probes: list, name: str, statement: str,
                         labels: list, what: str = "chained comparison",
                         unit: str = "link") -> "Probe":
    """Intent:
        Fold the per-part verdicts of a conjunction into one: proven
        iff every part is; falsified as soon as any part is (carrying
        that part's counterexample, naming which); holds when every
        part at least holds; else the weakest couldn't-decide (unknown
        over skipped). The single combination rule shared by chained
        comparisons, tuple claims, and function-wide safety
        predicates.

    Notes:
        `labels` names each part for the counterexample/sketch (e.g.
        "link 1: a <= b"); `what`/`unit` name the conjunction kind in
        the combined note. The reported route is the one the deciding
        parts report (`_conjunction_route`): every part for a proof,
        the holding parts for a `holds`, the deciding part otherwise.
    """
    def corroboration(probe) -> dict:
        return {k: v for k, v in (probe.meta or {}).items()
                if k.startswith("mathema.corroboration")
                or k in ("mathema.witness_executed",
                         "mathema.restore_failed")}

    def with_caveats(note: str, parts) -> str:
        caveats: list = []
        for part in parts:
            said = getattr(part, "_caveat", None)
            if said and said not in caveats:
                caveats.append(said)
        return "; ".join([note, *caveats])

    # what every part recorded at its missing inputs, merged per key
    missing: dict = {}
    for probe in probes:
        for key, per_param in ((probe.meta or {}).get("mathema.missing") or {}).items():
            if not isinstance(per_param, dict):
                missing.setdefault(key, per_param)
                continue
            into = missing.setdefault(key, {})
            for p, members in (per_param or {}).items():
                if isinstance(members, dict) and isinstance(into.get(p, {}), dict):
                    into.setdefault(p, {})
                    for word, said in members.items():
                        into[p].setdefault(word, said)
                else:
                    into.setdefault(p, members)
    carried = {"mathema.missing": missing} if missing else {}
    first_drawn = next((p for p in probes if (p.meta or {}).get("mathema.drawn")), None)

    def drawn_by(probe) -> dict:
        # the entries are the ones the part whose count is printed drew
        drawn = (probe.meta or {}).get("mathema.drawn") if probe is not None else None
        return {"mathema.drawn": drawn} if drawn else {}

    for probe, label in zip(probes, labels):
        if probe.verdict == "falsified":
            cx = probe.counterexample
            return Probe(name, statement, "falsified", n=probe.n,
                         route=probe.route,
                         counterexample=(
                             None if not cx
                             # a witness that already names the part
                             # (`at x = 1, ...`) needs no label before it
                             else cx if f"{label} = " in str(cx)
                             else f"{label}: {cx}"),
                         sketch=(f"{label}: {probe.sketch}" if probe.sketch
                                 else None),
                         note=with_caveats(f"{what} falsified at {label}",
                                           probes),
                         meta={**corroboration(probe), **carried,
                               **drawn_by(probe)} or None)
    verdicts = [p.verdict for p in probes]
    if all(v == "proven" for v in verdicts):
        # the definition rows each part's proof read through, in order
        rows: list = []
        for probe in probes:
            for row in (probe.meta or {}).get("mathema.definitions") or ():
                if row not in rows:
                    rows.append(row)
        sketches = [f"{label}: {p.sketch}" for p, label in zip(probes, labels)
                    if p.sketch]
        # a proof's quantifier every part states alike is the whole's
        quantifiers = {p.condition for p in probes}
        return Probe(name, statement, "proven",
                     route=_conjunction_route(
                         [p.route for p in probes], "derive"),
                     sketch="; ".join(sketches) or None,
                     condition=(quantifiers.pop() if len(quantifiers) == 1
                                else None),
                     note=f"every {unit} of the {what} is proven",
                     meta=({"mathema.definitions": rows} if rows else {})
                     | carried | drawn_by(first_drawn) or None)
    if all(v in ("proven", "holds") for v in verdicts):
        n = min((p.n for p in probes if p.n), default=0)
        carried = {**carried, **drawn_by(next((p for p in probes if p.n == n), None))}
        # an engine-bug flag on any part (a derive disproof nothing
        # reproduced) stays on the whole
        flagged = {k: v for p in probes for k, v in corroboration(p).items()
                   if k.startswith("mathema.corroboration")
                   or k == "mathema.restore_failed"}
        uncorroborated = [lbl for p, lbl in zip(probes, labels)
                          if "derive found a disproof" in (p.note or "")]
        note = with_caveats(f"every {unit} of the {what} holds", probes)
        # a part that passed only within the tolerance says so, with its gap
        gaps = [f"{lbl}: {clause}" for p, lbl in zip(probes, labels)
                for clause in (p.note or "").split("; ")
                if p.verdict == "holds" and _WITHIN.search(clause)]
        if gaps:
            note = "; ".join([note, *gaps])
        if uncorroborated:
            note += (f"; derive found a disproof at "
                     f"{', '.join(uncorroborated)} that no run of the code "
                     f"reproduced, which is probably a mathema bug worth "
                     f"reporting")
        return Probe(name, statement, "holds", n=n,
                     route=_conjunction_route(
                         [p.route for p in probes if p.verdict == "holds"],
                         "probe"),
                     note=note, meta={**flagged, **carried} or None)
    weakest = next(p for p, v in zip(probes, verdicts)
                   if v not in ("proven", "holds"))
    label = labels[probes.index(weakest)]
    return Probe(name, statement, weakest.verdict, route=weakest.route,
                 sketch=weakest.sketch,
                 note=f"{what} {weakest.verdict} at {label}: "
                      f"{weakest.note}",
                 meta={**corroboration(weakest), **carried, **drawn_by(first_drawn)})


#: the clause a probe's note gives a pass within the tolerance, with its gap
_WITHIN = re.compile(r"within the (?:default tolerance|tolerance \(|round-off)")


def passed_within_words(relation: str, gap: float, at: "str | None",
                        allowance: float, tolerance=None) -> str:
    """Intent:
        The clause a computation line's note gives a pass whose sides
        differ: the largest gap (`differs by` for an equality, `fails
        by` for an ordering), the point it was measured at, and the
        tolerance it fell within: the declared one as the claim writes
        it, else the default allowance's value at that point.
    """
    verb = "differs" if relation in ("==", "~=") else "fails"
    where = f" at {at}" if at else ""
    from ._allowance import allowance_text
    if tolerance is None:
        within = f"the default tolerance ({allowance_text(allowance)})"
    else:
        written = (tolerance.text() if isinstance(tolerance, ToleranceKind)
                   else _number_text(tolerance))
        within = f"the tolerance (declared {written})"
    return f"{verb} by {allowance_text(gap)}{where}, within {within}"


def _undrawable_drawn(cj, fn, facts, domain: dict) -> "str | None":
    """Intent:
        The reason a claim has no evaluable inputs when it would draw a
        parameter annotated with a class mathema has no way to draw
        (`Facts.undrawable`), else None. A parameter the claim binds to a
        language, or one a runtime type now names, is drawn; one the
        claim never names while it calls f (`f(Box((2, 3)))`) is not
        drawn.
    """
    from .runtime_types import realised_parameters
    undrawable = getattr(facts, "undrawable", None) or {}
    if not undrawable:
        return None
    srcs = [cj.lhs, cj.rhs, *(part for link in cj.links or ()
                              for part in (link[0], link[2]))]
    text = " ".join(str(s) for s in srcs if s)
    calls_f = re.search(r"(?<![\w.])f\s*\(", text) is not None
    bounds = {**(domain or {}), **(cj.domain or {})}
    realised = realised_parameters(facts)
    for p, cls in undrawable.items():
        if p in realised or getattr(bounds.get(p), "base_type", None) == "L":
            continue
        if calls_f and not re.search(rf"(?<![\w.]){re.escape(p)}\b", text):
            continue
        if p in ("self", "cls") and facts.params and p == facts.params[0]:
            from .runtime_types._receivers import method_receiver, undrawn_reason
            receiver = method_receiver(fn)
            why = (undrawn_reason(receiver[1]) if receiver is not None
                   else "the body does not show the fields it holds")
            return (f"no evaluable inputs: {p} is the receiver, an instance "
                    f"of {cls}, which mathema has no way to draw ({why}); "
                    f"check the method "
                    f"bound to an instance ({cls}(...).{getattr(fn, '__name__', 'f')}), "
                    f"or bind {p} in the claim (for {p} in L[...])")
        return (f"no evaluable inputs: {p} is annotated {cls}, a class "
                f"mathema has no way to draw; supply {cls} through a "
                f"runtime type adapter, or bind {p} in the claim "
                f"(for {p} in L[...])")
    return None


def _adjudicate_chain(cj, fn, facts, domain, trials, trials_scale,
                      extensive, float_companions=False,
                      ) -> "tuple[Probe, Probe | None]":
    """Intent:
        Adjudicate a chained comparison by running each pairwise link
        through the ordinary single-relation path and folding the
        results (`_combine_conjunction`). No proof logic is duplicated:
        a synthesized single-link Conjecture carries the same domain,
        funcs, assuming, route, and tolerance, so every mechanism
        (derive, the empirical fallback, assuming) applies per link.

    Notes:
        The synthesized links are adjudicated in one nested
        `check_conjectures` call so they share the caller's sampling
        setup. A named-reference `assuming` inside a chain is the one
        unsupported combination (the referenced sibling isn't in the
        per-link batch), rare enough to leave to a future pass. Returns
        the chain's verdict and, when `float_companions` is set, the
        chain's own companion, `<name>[float]`, folded from the links'
        by the same conjunction rule: when the chain is proven with
        every link's float companion spawned, or when it holds and a
        link's companion falsifies.
    """
    from dataclasses import replace as _replace

    link_cjs = []
    labels = []
    for i, (lhs, rel, rhs) in enumerate(cj.links, start=1):
        labels.append(f"link {i}: {statement_text(rel, lhs, rhs)}")
        link_cjs.append(_replace(cj, lhs=lhs, relation=rel, rhs=rhs,
                                 links=[], name=f"{cj.name}[link{i}]"))
    probes = check_conjectures(fn, link_cjs, domain=domain, trials=trials,
                               trials_downscale=trials_scale, facts=facts,
                               extensive=extensive,
                               float_companions=float_companions)
    link_names = {c.name for c in link_cjs}
    # each link's own finding over non-empty inputs; the empty input is
    # the chain's own line, below
    links = [_own_finding(p) for p in probes if p.name in link_names]
    # a link that does not read as a claim (an undeclared name, say)
    # makes the whole chain unreadable, whatever the other links decide
    refused = next((p for p in links
                    if (p.meta or {}).get("mathema.invalid_conjecture")), None)
    if refused is not None:
        return Probe(cj.name, _chain_statement(cj), refused.verdict,
                     route=None, note=refused.note,
                     meta={"mathema.invalid_conjecture": True}), None
    combined = _combine_conjunction(links, cj.name, _chain_statement(cj),
                                    labels)
    # the links' own empty-input lines are the chain's, one per sequence,
    # the first falsified one where any is
    empty: dict = {}
    for p in probes:
        if (p.meta or {}).get("mathema.family") == "is_empty_safe":
            if p.name not in empty or (p.verdict == "falsified"
                                       and empty[p.name].verdict != "falsified"):
                empty[p.name] = _replace(p, meta={**(p.meta or {}),
                                                  "mathema.companion_of": cj.name})
    combined.meta = {**(combined.meta or {}),
                     "mathema.chain_lines": list(empty.values())} if empty \
        else combined.meta
    # each link's float companion, with that link's label
    paired = [(p, label) for c, label in zip(link_cjs, labels)
              for p in probes if p.name.startswith(f"{c.name}[")
              and (p.meta or {}).get("mathema.family") != "is_empty_safe"]
    companions = [p for p, _label in paired]
    empty_broken = next((p for p in empty.values() if p.verdict == "falsified"), None)
    # a proven chain folds every link's companion; a chain that holds on
    # the probe standing in for derive keeps a link's companion only
    # where it falsifies, as a single claim's computation line does
    kept = (combined.verdict == "proven" and len(companions) == len(links)) or (
        combined.verdict == "holds"
        and any(p.verdict == "falsified" for p in companions))
    if not kept:
        if empty_broken is not None and combined.verdict != "falsified":
            combined = _falsified_by_empty_input(combined, empty_broken)
        return combined, None
    from .gates import companion_representation
    descriptor, _representation, representation_word = \
        companion_representation(cj.domain, facts)
    companion = _combine_conjunction(
        companions, companion_name(cj.name, descriptor), _chain_statement(cj),
        [label for _p, label in paired], what="float companion")
    companion.note = (f"the {representation_word} computation of {cj.name} ran "
                      f"link by link, and every link holds"
                      if companion.verdict == "holds" else
                      f"the {representation_word} computation of {cj.name} ran "
                      f"link by link; {companion.note}")
    broken = next((p for p in companions if p.verdict == "falsified"), None)
    if broken is not None:
        companion.stratum = broken.stratum
        # the folded line is falsified at the first failing link, so what
        # the conditioning says at that link's witness is its own
        found = (broken.meta or {}).get("mathema.conditioning")
        if found:
            companion.meta = {**(companion.meta or {}),
                              "mathema.conditioning": found}
        offered = ((broken.meta or {}).get(INFINITY_OFFER) or {}).get("bound")
        if offered is not None:

            def chain_with(bound):
                # the whole chain under `let |inf| be bound`: its folded
                # computation line, or, where none is kept, the chain
                # itself holding on the probe that stood in for derive
                again = check_conjectures(
                    fn, [_with_infinity(cj, bound)], domain=domain,
                    trials=trials, trials_downscale=trials_scale,
                    facts=facts, extensive=extensive, float_companions=True)
                rows = {p.name: p for p in again}
                line = rows.get(companion.name)
                if line is not None:
                    return line.verdict
                return "holds" if rows.get(cj.name) is not None \
                    and rows[cj.name].verdict == "holds" else "unknown"
            # the failing link's own offer, kept where the whole chain
            # holds under it
            if _computation_holds_with(chain_with, offered):
                companion.meta = {**(companion.meta or {}),
                                  INFINITY_OFFER: dict(
                                      broken.meta[INFINITY_OFFER])}
    combined.meta = {**(combined.meta or {}),
                     "mathema.float_companion": companion.name}
    if empty_broken is not None:
        combined = _falsified_by_empty_input(combined, empty_broken)
    return combined, companion


def _stamp_examine_route(probe, cj, fn, facts) -> None:
    """Intent:
        Restate a safety examination's route: a computation fact
        ESTABLISHED structurally is examined, not derived, so a safety
        predicate or a registered SafetyFamily name whose structural
        (derive) mechanism decided reports `examine`. The empirical half
        is ordinary sampling and keeps its real `probe` route (`probe` /
        `probe:algorithmic` / `probe:semi_analytical`): the route
        reflects the mechanism, not the claim's kind. The verdict
        already carries the SURETY (proven only for an established fact,
        holds for fail-to-refute).

    Notes:
        Mutates the probe in place, only when the claim is a safety
        examination and the route names a derive/probe mechanism,
        validation skips (route None) and non-safety claims pass
        through untouched.
    """
    if probe.route is None:
        return
    from .symbolic._matrix_lemmas import structure_properties
    if cj.relation in structure_properties():
        # a matrix structure predicate is a fact of matrix algebra about
        # a value, decided on derive by the matrix route or sampled on
        # the probe, never a computation fact
        return
    is_safety = cj.relation in routes.examine_predicates()
    if not is_safety:
        from .claim_families import SafetyFamily
        base = families.claim_base_name(cj.name)
        base_family = families.families().get(base)
        is_safety = (isinstance(base_family, SafetyFamily)
                     and _statement_is_family_claim(cj, base, base_family,
                                                    facts))
    if not is_safety:
        return
    root, _, _sub = probe.route.partition(":")
    if (root == "derive" and probe.verdict == "falsified"
            and "is_defined" in (region_row_kind(cj.name), cj.relation)
            and (probe.meta or {}).get("mathema.corroboration")
            == "reproduced"):
        # an is_defined falsification is decided by executing the
        # function at a point the computed region suggested, an
        # analytically seeded execution, never by the structure alone
        probe.route = "probe:semi_analytical"
        return
    if root == "derive":
        # a structural mechanism established the predicate (proven-
        # capable); the extensive-ladder detail folds into the plain
        # `examine` (the verdict already carries surety). This is the
        # one route `examine` names: the empirical half of a predicate
        # check is ordinary sampling and keeps its real `probe` route
        # (`probe` / `probe:algorithmic` / `probe:semi_analytical`),
        # since route reflects the mechanism, not the claim's kind.
        probe.route = "examine"


def _adjudicate_function_wide_safety(cj, fn, facts, domain, trials,
                                     trials_scale, extensive) -> "Probe":
    """Intent:
        Adjudicate a safety predicate stated over the function itself
        (`is_missing_safe(f)`, `is_pole_safe(f)`, ...): the
        conjunction of the same predicate over every numeric
        parameter, each adjudicated through the ordinary
        per-parameter path and folded by the chain rule, proven iff
        every parameter's own claim proves, falsified at the first
        parameter with a real counterexample (named), holds when
        every parameter at least holds.

    Notes:
        Numeric means every parameter that isn't a sequence, the
        N/Z/R/C-typed inputs a missing/pole/spelling hazard can
        actually reach. Only reachable when `f` isn't itself a real
        parameter name (a parameter literally named f keeps the
        ordinary per-parameter reading). The synthesized per-parameter
        claims run in one nested check_conjectures call, exactly as a
        chained comparison's links do.
    """
    from dataclasses import replace as _replace

    numeric = [p for p in facts.params
               if facts.param_kinds.get(p) not in SEQUENCE_KINDS]
    if cj.relation == "is_empty_safe":
        # the empty input belongs to the containers: they are the
        # parameters this one asks about
        numeric = [p for p in facts.params
                   if facts.param_kinds.get(p) in (*SEQUENCE_KINDS, "table")]
        if not numeric:
            scalar = facts.params[0] if facts.params else "the parameter"
            return Probe(cj.name, statement_text(cj.relation, "f", cj.rhs),
                         "skipped:misspecified", route=None,
                         note=(f"is_empty_safe(f) has no container parameter to test: "
                               f"{scalar} is a scalar; empty applies to a container"))
    statement = statement_text(cj.relation, "f", cj.rhs)
    if not numeric:
        if cj.relation == "is_missing_safe":
            containers = [p for p in facts.params
                          if facts.param_kinds.get(p) in SEQUENCE_KINDS
                          or facts.param_kinds.get(p) == "table"]
            from .runtime_types import realised_parameters
            runtime = {p: d.adapter for p, d in realised_parameters(facts).items()}
            first = containers[0] if containers else "the parameters"
            typed = f" ({runtime[first]})" if first in runtime else ""
            return Probe(cj.name, statement, "skipped", route=None,
                         note=(f"is_missing_safe(f) does not yet check container "
                               f"parameters such as {first}{typed}; its missing "
                               f"slots were tried by the claims and are listed in "
                               f"their records"))
        return Probe(cj.name, statement, "skipped", route=None,
                     note=f"{cj.relation}(f) covers the numeric "
                          f"parameters, and this function has none")
    # a negation is the positive over the whole function, inverted: each
    # parameter's claim is the positive one
    sub_cjs = [_replace(cj, lhs=p, name=f"{cj.relation}[{p}]", negated=False)
               for p in numeric]
    probes = check_conjectures(fn, sub_cjs, domain=domain, trials=trials,
                               trials_downscale=trials_scale, facts=facts,
                               extensive=extensive)
    combined = _combine_conjunction(probes, cj.name, statement, numeric,
                                    what=f"function-wide {cj.relation}",
                                    unit="parameter")
    if cj.relation == "is_missing_safe" and combined.verdict == "falsified":
        at = next((p.name.split("[", 1)[1].rstrip("]") for p in probes
                   if p.verdict == "falsified" and "[" in p.name), None)
        if at:
            combined.note = f"is_missing_safe(f) is false: see {at}."
    if cj.negated:
        combined = _negation_of(combined)
        combined.statement = f"not {statement.strip()}"
    return combined


def _negation_of(row: "Probe") -> "Probe":
    """Intent:
        The row of a negated predicate from the row its positive claim
        got. The negation states that the positive fails somewhere: a
        point where the positive failed when the code ran there is a
        witness, and the negation is proven; a proven positive
        falsifies the negation, its proof the witness; a positive that
        held at every sampled point says nothing about whether it fails
        elsewhere, so the negation is unknown. Any other verdict is
        kept.
    """
    def _replace(old, **changes):
        new = _dc_replace(old, **changes)
        if hasattr(old, "_caveat"):
            new._caveat = old._caveat
        return new
    if row.verdict == "falsified":
        return _replace(
            row, verdict="proven", counterexample=None, stratum=None,
            sketch=(f"the positive claim fails at {row.counterexample}, a "
                    f"point the code ran at, which proves its negation"))
    if row.verdict == "proven":
        return _replace(
            row, verdict="falsified",
            counterexample=("the positive claim is proven"
                            + (f": {row.sketch}" if row.sketch else "")))
    if row.verdict == "holds":
        said = ("the positive claim held at every sampled point, which "
                "says nothing about whether it fails elsewhere")
        return _replace(
            row, verdict="unknown",
            sketch=f"{said} ({row.note})" if row.note else said,
            note=f"{row.note or ''}; {said}".lstrip("; "))
    return row


#: why derive leaves a function's raise statements to the probe
_RAISES_UNREAD = ("derive cannot read the function's raise statements, so "
                  "it decides nothing about them; the probe runs the code "
                  "instead")


def _last_clause(note: str) -> str:
    """The last `; `-separated clause of a note, a `; ` inside
    parentheses not counting as a separator, nor the one inside the
    Decimal arithmetic clauses (`_decimal_rounding.REASONS`)."""
    from ._decimal_rounding import REASONS
    depth, cut = 0, 0
    for i, ch in enumerate(note):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(depth - 1, 0)
        elif ch == ";" and depth == 0 and note[i + 1:i + 2] == " " \
                and not any(i >= r.index(";")
                            and note.startswith(r, i - r.index(";"))
                            for r in REASONS):
            cut = i + 2
    return note[cut:]


def _derive_attempt_label(fallback: "Probe") -> str:
    """A short 'derive: <status> (<why>)' label for the attempt log,
    read off a stashed derive-undecided Probe; its
    mathema.derive_status meta (unliftable/undecided) and its own
    sketch/last-note reason."""
    status = (fallback.meta or {}).get("mathema.derive_status", "undecided")
    reason = fallback.sketch or _last_clause(fallback.note or "")
    reason = (reason or "").strip()
    # keep the trail readable: one clause, not the whole prior note
    if reason and reason.startswith("conjectured by"):
        reason = ""
    display = "underivable" if status == "unliftable" else status
    return f"derive: {display}" + (f" ({reason})" if reason else "")


#: the openings of a probe's shape clauses, each holding a `; ` of its own
_SHAPE_CLAUSES = ("shape of parameter ", "the draw for ", "no base kind applies to ")


def _last_probe_clause(note: str) -> str:
    """Intent:
        The last `; `-separated clause of a probe's note, a Decimal
        arithmetic clause (`_decimal_rounding.REASONS`) or a shape
        clause (`_SHAPE_CLAUSES`), each holding a `; ` of its own, kept
        whole when it ends the note.
    """
    from ._decimal_rounding import REASONS
    at = max(note.rfind(opening) for opening in _SHAPE_CLAUSES)
    if at >= 0:
        return note[at:]
    for reason in REASONS:
        _head, found, tail = note.rpartition(reason)
        if found and "; " not in tail:
            return reason + tail
    return note.rsplit("; ", 1)[-1]


def _probe_attempt_label(probed: "Probe") -> str:
    """A short 'probe: <status>' label for the attempt log."""
    if probed.verdict in ("holds", "falsified", "proven"):
        return f"probe: {probed.verdict}"
    if probed.verdict == "skipped" and probed.sketch \
            and "not implemented" in probed.sketch:
        return f"probe: {probed.sketch.split(', ')[0]}"
    reason = (probed.sketch or _last_probe_clause(probed.note or "") or "").strip()
    if reason.startswith("conjectured by"):
        reason = "inconclusive"
    return f"probe: {probed.verdict}" + (f" ({reason})" if reason else "")


def _probe_said(probed: "Probe") -> str:
    """Why running the code did not settle a claim either, in words:
    `the probe could not decide it either (no point of the claim could
    be drawn)`."""
    reason = (probed.sketch or _last_probe_clause(probed.note or "") or "").strip()
    if not reason or reason.startswith("conjectured by"):
        return "the probe could not decide it either"
    return f"the probe could not decide it either ({reason})"


def _merge_under(meta: dict, extra: dict) -> dict:
    """Intent:
        `meta` with `extra`'s keys added beneath it: a key already in
        `meta` keeps its value, except `mathema.language`, whose
        entries merge per key (an entry already present wins).
    """
    import copy
    out = dict(meta)
    for key, value in extra.items():
        if key == "mathema.language" and isinstance(value, dict) \
                and isinstance(out.get(key), dict):
            out[key] = {**copy.deepcopy(value), **out[key]}
        elif key not in out:
            out[key] = copy.deepcopy(value)
    return out


_WITNESS_SHRINK_EVALUATIONS = 400


def _witness_labels(cj, kinds, cj_domain) -> "tuple[tuple[str, ...] | None, set | None]":
    """Intent:
        `(names, shown)` for `_fmt` on a witness: every parameter by
        name, with only the ones the claim reads shown.
    """
    shown = set(_names_in_claim(cj))
    # a parameter the claim fills with a literal (`f(values, "info")`) is
    # shown too: its value is part of the point
    names = list(kinds)
    sides = [cj.lhs, cj.rhs] + [t for link in (cj.links or ()) for t in (link[0], link[2])]
    for side in sides:
        try:
            tree = ast.parse(side or "", mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "f":
                for i, arg in enumerate(node.args):
                    if isinstance(arg, (ast.Constant, ast.List, ast.Tuple)) \
                            and i < len(names):
                        shown.add(names[i])
                for kw in node.keywords:
                    if kw.arg and isinstance(kw.value, ast.Constant):
                        shown.add(kw.arg)
    return tuple(kinds), shown


def _exact_verdict(cj, code_l, code_r, env, fn, bound_funcs) -> "bool | None":
    """Intent:
        The claim at the point `env` in exact arithmetic: `fn` and the
        claim's `bound_funcs`, the functions as the exact reading runs
        them (`_exact_body.exact_callee`, each body read exactly and
        checked against its own float run), called on the point's exact
        values (`_exact_side.exact_sides` with `exact_calls`) under the
        fast wall-clock cap, the sides compared exactly (within the claim's
        own declared tolerance only for `~=`, `_exact_slack`). True or
        False, or
        None when the evaluation cannot be carried out exactly.

    Notes:
        `a ~= b` is `abs(a - b) <= ε`, ε the declared tolerance, else
        `DEFAULT_TOLERANCE`; every other relation is compared exactly
        when no tolerance is declared.
    """
    from ._exact_side import exact_sides
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    if not _inside_as_written(cj, env):
        return None
    decided = _EXACT_DECISIONS.get()
    key = (_exact_decision_key(cj, code_l, code_r, env, fn, bound_funcs)
           if decided is not None else None)
    if key is not None and key in decided and decided[key][0] is cj:
        return decided[key][1]
    try:
        exact = _with_timeout(
            lambda: exact_sides(code_l, code_r, env,
                                {"f": fn, **(bound_funcs or {})},
                                exact_calls=True),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    verdict = (None if exact is None
               else _exact_relation(cj, exact[0], exact[1]))
    if key is not None:
        # the claim is held with its decision, so no other claim takes
        # its id while the check runs
        decided[key] = (cj, verdict)
    return verdict


#: the exact decisions (`_exact_verdict`) one check has taken, each with
#: its claim, by claim, point and functions (`_exact_decision_key`), None
#: outside a check
_EXACT_DECISIONS: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_exact_decisions", default=None)


def _exact_decision_key(cj, code_l, code_r, env, fn, bound_funcs):
    """Intent:
        The key under which the exact decision of claim `cj` at the point
        `env` is the same decision wherever it is taken in one check: the
        claim, its relation, tolerance and negation, its two sides, the
        point's values (`_exact_body.memo_key`; the vocabulary's functions
        the point also carries are the same throughout the check)
        and the functions the sides call, each read from a function shown
        pure (`_exact_body.shown_pure`). None when a value has no key or
        a function is not a reading of one shown pure, so the decision is
        taken again.
    """
    from ._exact_body import memo_key, shown_pure
    point = memo_key(tuple(sorted(
        (k, v) for k, v in env.items()
        if k != "__builtins__" and not callable(v))))
    if point is None:
        return None
    readings = []
    for name, f in sorted({"f": fn, **(bound_funcs or {})}.items()):
        inner = f
        while getattr(inner, "__mathema_read_from__", None) is None \
                and getattr(inner, "__wrapped__", None) is not None:
            inner = inner.__wrapped__
        original = getattr(inner, "__mathema_read_from__", None)
        if original is None or not shown_pure(original):
            return None
        readings.append((name, id(original)))
    return (id(cj), cj.relation, repr(cj.tolerance),
            bool(getattr(cj, "negated", False)), code_l, code_r, point,
            tuple(readings))


#: the magnitude past which float64 rounds a value to an infinity
#: (round to nearest: the largest float plus half its unit in the last
#: place)
_OVERFLOW_THRESHOLD = 2 ** 1024 - 2 ** 970


def _within_an_ulp(left, right) -> bool:
    """Intent:
        Whether two compared sides lie within one unit in the last place
        of the larger, so that moving a literal to a neighbouring double
        could flip the comparison; True for sides that are not two real
        numbers, which this does not measure.
    """
    import math as _math
    from fractions import Fraction
    if isinstance(left, bool) or isinstance(right, bool) \
            or not isinstance(left, (int, float, Fraction)) \
            or not isinstance(right, (int, float, Fraction)):
        return True
    try:
        a, b = Fraction(left), Fraction(right)
        unit = _math.ulp(max(abs(float(a)), abs(float(b))))
    except (OverflowError, ValueError):
        return True
    return abs(a - b) <= Fraction(unit)


def _overflowed_last(text, env) -> bool:
    """Intent:
        Whether the claim side written `text`, evaluated in `env`,
        reaches its infinity at its last operation from finite operands:
        through any `abs(...)`, unary `-` or `+` wrapping it, the
        outermost operation whose operands are all finite numbers. False
        when an operand is itself infinite (the overflow was in an inner
        step), the side is a name or a literal, or it cannot be read.
    """
    import ast as _ast
    import math as _math
    if not text:
        return False
    try:
        node = _ast.parse(str(text), mode="eval").body
    except SyntaxError:
        return False
    while True:
        if isinstance(node, _ast.UnaryOp) and isinstance(
                node.op, (_ast.USub, _ast.UAdd)):
            node = node.operand
        elif isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) \
                and node.func.id == "abs" and len(node.args) == 1 \
                and not node.keywords:
            node = node.args[0]
        else:
            break
    if isinstance(node, _ast.BinOp):
        operands = [node.left, node.right]
    elif isinstance(node, _ast.Call):
        operands = [*node.args, *(k.value for k in node.keywords)]
    else:
        return False

    def value(expr):
        code = compile(_ast.Expression(body=expr), "<claim side>", "eval")
        return eval(code, {"__builtins__": {}}, env)

    for operand in operands:
        try:
            v = value(operand)
        except Exception:
            return False
        try:
            if not _math.isfinite(float(v)):
                return False
        except (TypeError, ValueError, OverflowError):
            # a matrix or other value: finite when every entry is
            try:
                import numpy as _np
                if not _np.all(_np.isfinite(_np.asarray(v, dtype=float))):
                    return False
            except Exception:
                return False
    return True


def _overflow_reading(code_l, code_r, env, sides,
                      texts=(None, None)) -> "tuple | None":
    """Intent:
        The sides of a draw with each infinity the claim's own float
        arithmetic produced from finite values (a side holding one that
        names no infinity itself: `inf`, `oo`, a constant bound to one)
        read as what it stands for, a finite value of that sign at or
        past float64's overflow threshold, 2**1024 - 2**970: against a
        finite side below that threshold, or an infinity the claim
        writes, that decides the relation by sign. This holds only when
        the overflowing operation is the side's last one, up to `abs`
        and a sign (`_overflowed_last`, reading the side's source in
        `texts`): an overflow in an inner step leaves the side's value
        unknown. None when the point is not evaluable: both sides
        overflowed, the overflow is not the side's last operation, the
        other side is an exact number at or past the threshold itself,
        or a side is not a single number. `sides` unchanged when nothing
        overflowed.
    """
    import math as _math
    from fractions import Fraction

    from .probing import holds_inf
    sympy = sys.modules.get("sympy")

    def infinite(value) -> bool:
        if isinstance(value, float):
            return _math.isinf(value)
        return sympy is not None and isinstance(value, sympy.Basic) \
            and value in (sympy.oo, -sympy.oo, sympy.zoo)

    def writes_infinity(code) -> bool:
        names = set()
        stack = [code]
        while stack:
            c = stack.pop()
            names.update(c.co_names)
            stack.extend(k for k in c.co_consts if hasattr(k, "co_names"))
        return any(infinite(env.get(n)) or n in ("inf", "oo", "infinity")
                   for n in names)

    overflowed = [i for i, (code, side) in enumerate(((code_l, sides[0]),
                                                      (code_r, sides[1])))
                  if code is not None and holds_inf(side)
                  and not writes_infinity(code)]
    if not overflowed:
        return sides
    if len(overflowed) == 2:
        return None
    i = overflowed[0]
    mine, other = sides[i], sides[1 - i]
    if not isinstance(mine, float):
        return None
    if not _overflowed_last(texts[i], env):
        return None
    if isinstance(other, bool) or not isinstance(other, (int, float,
                                                         Fraction)):
        return None
    if not (isinstance(other, float) and _math.isinf(other)):
        try:
            if abs(Fraction(other)) >= Fraction(_OVERFLOW_THRESHOLD):
                return None
        except (TypeError, ValueError, OverflowError):
            return None
    beyond = Fraction(2) ** 1024 * (1 if mine > 0 else -1)
    out = list(sides)
    out[i] = beyond
    return tuple(out)


def _exact_relation(cj, left, right) -> "bool | None":
    """Intent:
        The claim's relation between two exact sides, decided exactly:
        `a ~= b` as `abs(a - b) <= ε`, every other relation exactly
        whatever bare tolerance is declared, a tolerance kind as the
        whole allowance at each pair compared. A side sympy computed (a
        root, a transcendental value of a body read exactly) is settled
        symbolically (`_exact_side.decide_symbolic`), never under a
        tolerance kind. None when the relation does not apply to the
        values or sympy leaves it open.
    """
    from ._exact_side import decide_symbolic, is_symbolic_side
    if is_symbolic_side(left) or is_symbolic_side(right):
        if isinstance(cj.tolerance, ToleranceKind):
            return None
        return decide_symbolic(cj.relation, left, right, _exact_slack(cj))
    if isinstance(cj.tolerance, ToleranceKind):
        # a tolerance kind is the whole allowance at each pair compared,
        # the exact values decided exactly
        return relation_within(left, right, cj.relation,
                               cj.tolerance, 0.0, None)
    return relation_holds_elementwise(
        left, right, cj.relation, _exact_slack(cj),
        exact_inequality=True, rel_tol=0.0)


def _exact_slack(cj) -> float:
    """The absolute slack a claim's relation gets when it is decided
    exactly: for `~=`, which is `abs(a - b) <= ε`, ε, the declared
    tolerance else `DEFAULT_TOLERANCE`; 0 for every other relation,
    decided exactly on the mathematics line whatever tolerance is
    declared (a declared tolerance binds the computation line only)."""
    if cj.relation != "~=":
        return 0.0
    return cj.tolerance if cj.tolerance is not None else DEFAULT_TOLERANCE


def _inside_as_written(cj, env) -> bool:
    """Intent:
        Whether every coordinate of the executed point lies in the
        claim's domain read as written: a draw at an interval end
        written as a decimal is the float nearest that decimal, which
        can lie past it. A bound that is not a union of intervals or a
        finite set of numbers is not checked.
    """
    from fractions import Fraction

    from ._exact_witness import Undecided, in_bound
    for name, bound in (cj.domain or {}).items():
        value = env.get(name)
        values = (list(value) if isinstance(value, (list, tuple))
                  else value.ravel().tolist() if hasattr(value, "ravel")
                  else [value])
        for v in values:
            if not isinstance(v, float) or v != v or v in (float("inf"),
                                                           float("-inf")):
                continue
            q = Fraction(v)
            pieces = getattr(bound, "pieces", None)
            try:
                if not in_bound(q, bound):
                    return False
            except Undecided:
                sets = [p for p in (pieces or ()) if isinstance(p, frozenset)]
                members = [m for p in sets for m in p
                           if isinstance(m, (int, float))
                           and not isinstance(m, bool)]
                if members and len(sets) == len(pieces or ()) and q not in {
                        Fraction(repr(m)) if isinstance(m, float)
                        else Fraction(m) for m in members}:
                    return False
    return True


#: magnitudes past which a draw is a corner of the number representation
_CORNER_LARGE, _CORNER_SMALL = 1e150, 1e-150


def _magnitude_corner(args) -> bool:
    """Intent:
        Whether an executed point is a magnitude corner: every number in
        it finite, and some number at least 1e150 or nonzero and at most
        1e-150 in magnitude, where float arithmetic overflows or
        underflows although the exact value is finite.
    """
    import math
    values: list = []

    def collect(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            values.append(float(v))
        elif isinstance(v, (list, tuple, set, frozenset)):
            for u in v:
                collect(u)
        elif hasattr(v, "ravel"):
            for u in v.ravel().tolist():
                collect(u)
        elif hasattr(v, "tolist"):
            collect(v.tolist())
    for a in args:
        collect(a)
    if not values or not all(math.isfinite(v) for v in values):
        return False
    return any(abs(v) >= _CORNER_LARGE or 0 < abs(v) <= _CORNER_SMALL
               for v in values)


def _as_written_words(cj, code_l, code_r, env, calls) -> str:
    """Intent:
        The words a witness carries when a claim with a literal longer
        than a double is false read as written while its float64 sides
        pass: that the sides were in float64, then the sides read as
        written and the relation between them, false; or, where the
        sides cannot be shown, that it is false read as written.
    """
    from ._brute_force import _exact_text
    sides = _exact_point_sides(code_l, code_r, env, *calls)({})
    if sides is None:
        return " in float64, and false with its literals read as written"
    left, right = (_exact_text(v) for v in sides)
    return (f" in float64; read as written the sides are {left} and "
            f"{right}, and {left} {cj.relation} {right} is false")


def _exact_point_sides(code_l, code_r, env, fn, bound_funcs):
    """A function of a point (`{param: exact value}`) evaluating the
    claim's sides with `fn` and `bound_funcs` (the functions as the exact
    reading runs them, `_exact_body.exact_callee`) called on those exact
    numbers, under the fast cap; None where it cannot."""
    from ._exact_side import exact_sides
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout

    def at(point):
        try:
            return _with_timeout(
                lambda: exact_sides(code_l, code_r, {**env, **point},
                                    {"f": fn, **(bound_funcs or {})},
                                    exact_calls=True),
                FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            return None
    return at


def _called_point(f_call, facts, env: dict, kinds: dict) -> dict:
    """Intent:
        The point f was last called at, `{param: value}`: the arguments
        of its last returning call (a literal the claim passes, a pin, a
        default included), else the sampled values of the parameters.
    """
    calls = [c for c in getattr(f_call, "calls", []) or [] if c[0] == "returned"]
    if calls:
        _kind, _out, args, kwargs = calls[-1]
        point = dict(zip(list(facts.params), args))
        point.update(kwargs or {})
        if point:
            return point
    return {p: env.get(p) for p in kinds}


def _exactly_holds_at(cj, code_l, code_r, env, fn, bound_funcs) -> bool:
    """Whether `_exact_verdict` finds the claim true at the point."""
    return _exact_verdict(cj, code_l, code_r, env, fn, bound_funcs) is True


def _stands_in_for_derive(ctx: "_ClaimContext") -> bool:
    """Intent:
        Whether this probe stands in for a derive attempt that could not
        settle the mathematics (the wall clock, or sympy unable to close
        the identity), or for any derive attempt that did not settle a
        claim on route "derive", whose probe is a falsifier of the
        mathematics. Its draws then judge the mathematics, so a failure
        of the float computation at a point where the claim holds exactly
        belongs to the computation line. Where derive does not apply at
        all (an unliftable or unsupported claim) on another route the
        probe is the computation line itself, and such a point falsifies
        it.
    """
    fallen = ctx.derive_undecided
    if fallen is None:
        return False
    return ctx.cj.route == "derive" or \
        (fallen.meta or {}).get("mathema.derive_status") == "undecided"


def _representation_word(cj_domain, facts) -> str:
    """The computation's representation in words ("float64")."""
    from .gates import companion_representation
    return companion_representation(cj_domain, facts)[2]


def _bound_funcs_of(cj) -> dict:
    """The claim's bound functions, a dotted reference resolved to the
    callable it names, as the derive stage resolves them."""
    try:
        return {name: (v if callable(v) else _resolve_bound_ref(v))
                for name, v in cj.funcs.items()}
    except AttributeError:
        return {}


def _claim_side_has_exact_value(code_l, code_r, env: dict,
                                callees: dict) -> "bool | None":
    """Intent:
        Whether the claim's sides have a value at the point `env` when
        read exactly: every number of the point and every result of a
        callee in `callees` read as the exact rational it holds, and the
        claim's own functions (`exp`, `log`, ...) as sympy's over the
        reals. True when each side is a finite real number there; False
        when a side divides by zero, leaves the reals at any step or is
        not finite in that reading; None when it cannot be read so (a
        value or function with no exact reading).
    """
    import sympy

    from ._math_vocab import _MATH_ATTRS, _SYMPY_FUNCS

    class _NoReading(Exception):
        pass

    class _NotReal(Exception):
        pass

    def real_only(function, arithmetic=False):
        # the claim's functions are the real ones: `log(-1)`, `sqrt(-1)`
        # and a negative number to a fractional power have no value.
        # With `arithmetic` (the claim's own `+ - * / **` on finite real
        # operands), a nan is an exact `0 / 0` and has no value. A
        # function's own nan (sympy's `arg(0)`) is not read as one: the
        # side then has no exact reading.
        def call(*args):
            out = function(*args)
            if isinstance(out, sympy.Basic):
                if out.is_extended_real is False or (
                        arithmetic and out.has(sympy.nan)):
                    raise _NotReal
                if out.is_extended_real is None:
                    raise _NoReading
            return out
        return call

    def exact(value):
        if isinstance(value, bool):
            raise _NoReading
        if isinstance(value, int):
            return sympy.Integer(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise _NoReading
            return _exact_rational(value)
        raise _NoReading

    def read_callee(callee):
        def call_exactly(*args):
            floats = [float(a) if isinstance(a, sympy.Basic) else a
                      for a in args]
            return exact(callee(*floats))
        return call_exactly

    scope: dict = {}
    for name, value in env.items():
        if name == "__builtins__":
            continue
        if name in callees:
            continue
        if name in _SYMPY_FUNCS:
            scope[name] = real_only(_SYMPY_FUNCS[name])
        elif name in _MATH_ATTRS:
            scope[name] = _MATH_ATTRS[name]
        elif callable(value) or (isinstance(value, float)
                                 and not math.isfinite(value)):
            # a word the claim may not read; read, it has no exact value
            continue
        else:
            try:
                scope[name] = exact(value)
            except _NoReading:
                return None
    for name, fn_ in _SYMPY_FUNCS.items():
        scope.setdefault(name, real_only(fn_))
    from ._linalg_eval import _OPERATORS, ARITH
    # the claim's own arithmetic (`a / b` compiles to this word) on the
    # exact values
    scope[ARITH] = real_only(lambda op, a, b: _OPERATORS[op](a, b), True)
    for name, callee in callees.items():
        scope[name] = read_callee(callee)
    try:
        sides = [eval(code, {"__builtins__": {}}, scope)
                 for code in (code_l, code_r) if code is not None]
    except (ZeroDivisionError, _NotReal):
        return False
    except Exception:
        return None
    for side in sides:
        if isinstance(side, (int, float)) and not isinstance(side, bool):
            side = sympy.sympify(side)
        if not isinstance(side, sympy.Basic) or not side.is_number:
            return None
        if side.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
            return False
        if side.is_real is False:
            return False
        if side.is_finite is not True or side.is_real is not True:
            return None
    return True


def _claim_side_valued_exactly(code_l, code_r, env: dict,
                               callees: dict) -> str:
    """Intent:
        `_claim_side_has_exact_value` under the fast wall-clock cap, as
        one of four readings of the claim's sides at `env`: "valued"
        (each has a finite real value read exactly), "no value" (read
        exactly, one has no real value), "unread" (the exact reader
        cannot read a side) or "capped" (the reading hit the cap). Only
        "no value" is evidence against the claim at the point.
    """
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    try:
        read = _with_timeout(
            lambda: _claim_side_has_exact_value(code_l, code_r, env, callees),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return "capped"
    return {True: "valued", False: "no value"}.get(read, "unread")


def _unread_side_words(unread_at: "str | None", capped_at: "str | None",
                       undecided_at: "str | None", cap_seconds) -> str:
    """Intent:
        The draws whose claim side was not read exactly, in words with
        no `; ` of their own, so `_last_probe_clause` of an unknown row
        holds them whole: the first side the exact reader could not
        read (`unread_at`, left out when `undecided_at` already names
        that draw) and the draw whose reading hit the cap
        (`capped_at`). Empty when there is neither.
    """
    words = []
    if unread_at is not None and not (undecided_at or "").startswith(
            f"{unread_at}:"):
        words.append(f"the claim's own side has no exact reading at "  # :draft
                     f"{unread_at}")
    if capped_at is not None:
        words.append(f"reading the claim's own side exactly hit the "  # :draft
                     f"{cap_seconds}s wall-clock cap at {capped_at}, and no "
                     f"later draw's side was read exactly")
    return ", and ".join(words)


def _exactly_decided(cj, code_l, code_r, env, callees, ok, *,
                     within: "float | None" = None, input_scaled: float = 0.0,
                     side: "int | None" = None):
    """Intent:
        The relation at the point `env` holds, re-decided with the claim's
        sides evaluated exactly (`_exact_side.exact_sides`): the function's
        results read as the exact values it returned, the claim's own
        literals and arithmetic exact, compared within the computation
        allowance (`_allowance.relation_within`; with `within` given,
        within that absolute allowance alone, `_exact_slack(cj)` for an
        exact comparison). `ok` (the float verdict) comes back unchanged
        when the sides cannot be computed exactly.
    """
    from ._allowance import relation_within
    from ._exact_side import exact_sides
    exact = exact_sides(code_l, code_r, env, callees)
    if exact is None:
        return ok
    declared = cj.tolerance if cj.tolerance is not None else within
    held = relation_within(exact[0], exact[1], cj.relation, declared,
                           input_scaled, side,
                           exact_inequality=cj.tolerance is None)
    return ok if held is None else held


def _failure_at(cj, kinds, env, args, code_l, code_r, labels=(None, None)) -> "str | None":
    """Intent:
        The counterexample text the claim fails with at `args` (a raise,
        a membership, or a comparison, in the claim loop's own words),
        or None when it holds there or cannot be evaluated.
    """
    from ._decimal_rounding import holds_decimal, may_touch_decimal, watched
    trial_env = dict(env)
    for p, v in zip(kinds, args):
        trial_env[p] = v
    hooked = holds_decimal(list(args)) or may_touch_decimal(
        *(v for v in env.values() if callable(v)))
    try:
        with watched(hooked) as watch:
            lv = eval(code_l, {"__builtins__": {}}, trial_env)
            rv = eval(code_r, {"__builtins__": {}}, trial_env) if code_r is not None else None
    except Exception as e:
        if inputs_missing(args) and cj.relation not in ("in", "not in"):
            # a raise at a missing input is classified, not judged
            return None
        return (f"{_fmt(tuple(args), *labels)}: raised {_exits.exception_name(e)}, narrow "
                "the claim's domain to where every call returns, or state "
                "the raising region as its own raises(...) claim")
    if watch.unread(lv, rv):
        from ._decimal_rounding import touched_decimal
        touched_decimal(*(v for v in env.values() if callable(v)))
    if watch.rounded:
        # a Decimal operation rounded: the point decides nothing, unless
        # the sides miss by more than the rounding can account for
        from ._allowance import relation_within
        from ._decimal_rounding import beyond_rounding
        if beyond_rounding(lv, rv, cj.relation, watch.precision,
                           lambda a, b: relation_within(
                               a, b, cj.relation, cj.tolerance, 0.0, None,
                               exact_inequality=cj.tolerance is None)):
            return (f"{_fmt(tuple(args), *labels)}: {lv!r} vs {rv!r}, where "
                    f"a Decimal operation rounded, by more than rounding of the final "
                    f"values to {watch.precision} digits can account for")
        return None
    if holds_decimal(lv) or holds_decimal(rv):
        # a Decimal no watched context rounded may have rounded where no
        # flag was read: a failure only past the rounding bound
        from ._allowance import relation_within
        from ._decimal_rounding import beyond_rounding
        precision = watch.precision
        if beyond_rounding(lv, rv, cj.relation, precision,
                           lambda a, b: relation_within(
                               a, b, cj.relation, cj.tolerance, 0.0, None,
                               exact_inequality=cj.tolerance is None)):
            return (f"{_fmt(tuple(args), *labels)}: {lv!r} vs {rv!r}, where "
                    f"a Decimal operation may have rounded unseen, by more "
                    f"than rounding of the final values to {precision} "
                    f"digits can account for")
        return None
    if cj.relation in ("in", "not in"):
        if cj.rhs_bound is not None:
            sizes = _shapes.axis_sizes(cj.domain or {}, dict(zip(kinds, args)))
            member = _membership_member(lv, cj.rhs_bound, sizes)
        else:
            try:
                member = lv in rv  # type: ignore[operator]
            except TypeError:
                return None
        if member != (cj.relation == "in"):
            return (f"{_fmt(tuple(args), *labels)}: {lv!r} is "
                    f"{'not ' if cj.relation == 'in' else ''}in {cj.rhs}")
        return None
    missing_in = inputs_missing(args)
    if missing_in and inputs_missing([lv]):
        # a missing output at a missing input is classified, not judged
        return None
    if not missing_in and (holds_nan(lv) or holds_nan(rv)):
        return f"{_fmt(tuple(args), *labels)}: {lv!r} vs {rv!r}, and a nan is no value"
    if not missing_in and "absent" in (missing_class(lv), missing_class(rv)):
        # absence compares as absence: None agrees with None under == and
        # ~=, and fails against a value, under != and under an ordering
        from ._missing_words import absence_agrees, absence_words
        if absence_agrees(lv, rv, cj.relation):
            return None
        return (f"{_fmt(tuple(args), *labels)}: {lv!r} vs {rv!r}, "
                f"{absence_words(lv, rv, cj.relation)}")
    from ._allowance import reference_side, relation_within
    side = reference_side(cj)
    ok = relation_within(lv, rv, cj.relation, cj.tolerance, 0.0, side,
                         exact_inequality=cj.tolerance is None)
    if ok is False:
        callees = {k: v for k, v in trial_env.items()
                   if callable(v) and (k == "f" or k in (cj.funcs or {}))}
        if _exactly_decided(cj, code_l, code_r, trial_env, callees, ok,
                            side=side) is True:
            return None
        _corrections.record_miss(lv, rv, dict(zip(kinds, args)))
        return f"{_fmt(tuple(args), *labels)}: {lv!r} vs {rv!r}"
    return None


def _shrink_language_witness(cj, kinds, cj_domain, env, args, code_l, code_r,
                             outside=None):
    """Intent:
        `(args, counterexample, steps)`: the witness shrunk inside each
        language-bound parameter's language, one of the language's own
        `shrink` candidates at a time, keeping a candidate only when it
        is in the claim's domain for that parameter, the claim still
        fails there and the failure is not one `outside` excludes,
        within `_WITNESS_SHRINK_EVALUATIONS` evaluations; None when the
        failure does not reproduce. `outside`, called after each
        evaluation, says whether that evaluation fell outside the
        claim's premise (a raise of `f` under `f is defined`).
    """
    from .domain import LanguageRef, domain_contains, path_bindings_hold
    from .languages import resolve_language
    args = list(args)
    labels = _witness_labels(cj, kinds, cj_domain)
    current = _failure_at(cj, kinds, env, args, code_l, code_r, labels)
    if current is None:
        return None
    budget, steps = _WITNESS_SHRINK_EVALUATIONS, 0
    names = list(kinds)
    improved = True
    while improved and budget > 0:
        improved = False
        for i, p in enumerate(names):
            bound = cj_domain.get(p)
            if getattr(bound, "base_type", None) != "L":
                continue
            languages = []
            for piece in bound.pieces:
                if isinstance(piece, LanguageRef):
                    try:
                        languages.append(resolve_language(piece))
                    except Exception:
                        continue
            for language in languages:
                try:
                    if not language.contains(args[i]):
                        continue
                    candidates = iter(language.shrink(args[i]))
                except Exception:
                    continue
                while budget > 0:
                    # candidates are taken as they come, so a long value
                    # is not expanded into every candidate up front
                    try:
                        candidate = next(candidates)
                    except StopIteration:
                        break
                    except Exception:
                        break
                    try:
                        inside = (domain_contains(candidate, bound)
                                  and path_bindings_hold(candidate, p, cj_domain))
                    except Exception:
                        inside = False
                    if not inside:
                        continue
                    budget -= 1
                    trial = [*args[:i], candidate, *args[i + 1:]]
                    failure = _failure_at(cj, kinds, env, trial, code_l, code_r, labels)
                    if outside is not None and outside():
                        continue
                    if failure is not None:
                        args, current, steps, improved = trial, failure, steps + 1, True
                        break
                if improved:
                    break
            if improved:
                break
    return args, current, steps


def _arbitrate_empirical_fallback(probed: "Probe", ctx: "_ClaimContext") -> "Probe":
    """Intent:
        Decide which report stands when a route="best"/"derive" claim
        fell through to probing, and record the full cross-route
        attempt trail. Empirical evidence (holds/falsified) supersedes
        the derive unknown; a falsification is as strong from either
        route, and holds is evidence where there was none, while a
        probe that couldn't adjudicate either hands back the derive
        attempt's richer diagnosis. Either way the winning Probe's note
        lists every route tried and why each did or didn't decide.

    Notes:
        The structured mathema.derive_status / mathema.timeout meta is
        carried onto the winning Probe regardless of who adjudicated,
        so a coverage measurement keeps the derive-route signal. When
        derive's report stands, the probe's own meta (a family's
        resolved target, a probe gap) is merged beneath derive's.
    """
    fallback = ctx.derive_undecided
    if fallback is None:
        return probed
    if probed.verdict not in ("proven", "holds", "falsified"):
        # the probe route couldn't evaluate the claim's own text (a
        # calculus law), numeric evidence on the LIFTED intermediate
        # is the remaining route, and it supersedes the unknown the
        # same way ordinary probe evidence would
        lifted_numeric = _lifted_numeric_fallback(
            ctx, ctx.cj, ctx.statement, ctx.note, ctx.cj_domain)
        if lifted_numeric is not None:
            probed = lifted_numeric
    trail = (f"routes attempted, {_derive_attempt_label(fallback)}; "
             f"{_probe_attempt_label(probed)}")
    # "proven" from the empirical side exists only for an ESTABLISHED
    # examination (the family verdict contract requires the
    # exhaustive-coverage sketch), so it supersedes like any evidence;
    # a probe that found no value to compare says why, which is the
    # reason the claim stays open
    winner = (probed if probed.verdict in ("proven", "holds", "falsified",
                                           "skipped:misspecified")
              or (probed.meta or {}).get("mathema.missing_unknown")
              else fallback)
    capped = ((fallback.meta or {}).get("mathema.witness_exact_run") in (
        "not reproduced", "cannot run") and probed.verdict == "holds")
    if (fallback.meta or {}).get("mathema.premise_no_value") \
            and probed.verdict in ("proven", "holds"):
        # derive found the claim failing where the premise has no value:
        # draws that pass elsewhere do not settle that point
        winner = fallback
    if capped:
        # a certified disproof no exact run reproduced and a sample with
        # no failure disagree: the claim stays unknown, the draws in the note
        drawn = probed.n or 0
        fallback.note = (f"{fallback.note}; the probe's {drawn} "
                         f"draw{'s' if drawn != 1 else ''} found no "
                         f"counterexample, which disagrees with the "
                         f"certificate and does not settle the claim"
                         ).lstrip("; ")
        winner = fallback
    # the note leads with the deciding route's own sentence; the route
    # log is kept on the record's meta
    if winner is probed and probed.verdict in ("proven", "holds", "falsified"):
        why = _derive_attempt_label(fallback).split("(", 1)
        reason = why[1].rsplit(")", 1)[0] if len(why) > 1 else ""
        # a next step rides on its own line inside the reason
        reason, *then = reason.split("\n")
        branch = re.search(r"line (\d+) \('([^']*)'\)", reason or "")
        needs = re.search(r"needs a domain specific enough for ([\w, ]+)", reason or "")
        told = (f"derive could not decide the branch at line {branch.group(1)} "
                f"({branch.group(2)})"
                + (f": it needs a domain specific enough for {needs.group(1).strip()}"
                   if needs else "")
                + ", so the probe decided it by running the code" if branch else
                "derive could not show whether f raises here (it returns a "
                "value in this domain), so the probe decided it by running "
                "the code" if "rather than raising" in reason else
                reason if reason.startswith("derive ") and (
                    "the probe" in reason or "running the code" in reason) else
                f"{reason}, so the probe decided it by running the code"
                if reason.startswith("derive ") else
                f"derive could not decide it ({reason}), so the probe decided "
                f"it by running the code"
                if reason else "derive could not decide it, so the probe "
                               "decided it by running the code")
        winner.note = f"{winner.note}; {told}".lstrip("; ")
        if then:
            # the next step, condition first and command last, goes on
            # a line of its own after the whole note (see _check_built)
            winner.meta = {**(winner.meta or {}), "mathema.next_steps": then}
    elif winner is fallback and not capped:
        # derive's own report stands; the note says why the probe could
        # not settle it either
        winner.note = f"{winner.note}; {_probe_said(probed)}".lstrip("; ")
    winner.meta = {**(winner.meta or {}), "mathema.routes_attempted": trail}
    carried = {k: v for k, v in (fallback.meta or {}).items()
               if k.startswith("mathema.derive") or k == "mathema.timeout"
               or k.startswith("mathema.corroboration")}
    if carried:
        winner.meta = {**(winner.meta or {}), **carried}
    if winner is fallback and probed.meta:
        winner.meta = _merge_under(winner.meta or {}, probed.meta)
    if (fallback.meta or {}).get("mathema.corroboration") == "uncorroborated":
        # the engine-bug signal must survive whichever route wins: a
        # symbolic disproof nothing reproduced was claimed here, and a
        # later reader (or the maintainer) needs to see that. A claim
        # form with no point evaluation had no reproduction attempted,
        # so that note names the missing witness instead.
        from .corroboration import (EXACT_ARITHMETIC_ONLY,
                                    EXACT_ARITHMETIC_ONLY_NOTE,
                                    WITNESS_NOT_RUN)
        if ((fallback.meta or {}).get("mathema.corroboration_reason")
                == WITNESS_NOT_RUN):
            # a family's counterexample mathema did not run: the row's
            # own note says so, and nothing points at mathema's engines
            pass
        elif (fallback.meta or {}).get("mathema.corroboration_unexecutable"):
            winner.note = (f"{winner.note}; derive found a disproof it could "
                           f"not check by running the code, since this claim "
                           f"has no single point to evaluate")
        elif ((fallback.meta or {}).get("mathema.corroboration_reason")
              == EXACT_ARITHMETIC_ONLY):
            winner.note = (f"{winner.note}; derive found a disproof that "
                           f"no run of the code reproduced "
                           f"({EXACT_ARITHMETIC_ONLY_NOTE})")
        else:
            winner.note = (f"{winner.note}; derive found a disproof that "
                           f"no run of the code reproduced, which is probably "
                           f"a mathema bug worth reporting")
    return winner


@dataclass
class _ClaimContext:
    """One claim, validated and ready for a route to adjudicate: the
    parsed conjecture, its rendered statement, the note accumulated so
    far (validation appends its own inferences to it), the fully merged
    per-claim domain, the claim's bound extra-function names, and;
    once the orchestration loop has looked it up, the registered
    claim family, if any."""
    cj: Conjecture
    statement: str
    note: str
    cj_domain: dict
    extra: frozenset
    family: object | None = None
    derive_undecided: "Probe | None" = None
    derive_intermediates: "tuple | None" = None
    # (lhs_expr, rhs_expr, params) from an undecided derive attempt:
    # the resolved symbolic sides the numeric fallback samples when the
    # probe route cannot evaluate the claim's own text (a calculus law)
    assumption: "list | None" = None
    # the interpreted `assuming <...>,` clause, parsed as a list of
    # (never adjudicated) relation Conjectures; one per `and`-joined
    # conjunct. Both routes constrain themselves to the region where
    # ALL of them hold: derive by excluding raise guards and
    # strengthening ask()'s context, probe by rejection sampling.
    assumption_display: str = ""
    assume_defined: bool = False
    # a value claim binding no domain for the parameters f's own raise
    # branches read: those branches refuse their inputs, outside the
    # working domain, so derive excludes them and the probe skips (and
    # counts) the draws they refuse
    exclude_own_guards: bool = False
    # an unbound method's receiver, `{name: probing.Instances}`: the
    # instances of its class the routes that run the code draw it as,
    # kept apart from `cj_domain`, which the mathematics reads
    receiver: dict = field(default_factory=dict)
    # the parameters the body reads as sequences whose values the claim
    # binds (`_bound_as_values`)
    bound_as_values: tuple = ()
    guard_refused: int = 0
    # draws a path binding rejected because the path reached no value
    # (an index past the end, a field holding None) the bound does not
    # admit: outside the binding, counted in the record
    path_no_value: int = 0
    # the generic probe's sampling plan for this claim, once it has run
    sampling_plan: "object | None" = None
    # matrix-structure premises: {param: (prop, ...)} the sampler
    # synthesises to, and the derive backend turns into sympy
    # assumptions (Q.symmetric, Q.positive_definite, ...)
    premise_structures: dict = field(default_factory=dict)
    # the parameters the probe draws whose shape rests on the code (a
    # default or a body use), `{param: ParameterShape}`
    drawn_shapes: dict = field(default_factory=dict)
    # the parameters whose shape nothing establishes, drawn as floats on
    # mathema's assumption
    assumed_float: list = field(default_factory=list)
    # the parameters with a string use the probe has no strings to draw
    # for: drawn as an unannotated parameter is
    string_seen: list = field(default_factory=list)
    # whether f has returned on a draw of this claim's probe
    f_returned: bool = False
    # the parameters the claim holds at a literal, a kept default or a
    # pin rather than drawing them
    shape_held: frozenset = frozenset()
    # True for `assuming is_defined(f)`: the claim quantifies over the
    # exact region where every call to f returns, derive excludes
    # f's raise regions by construction (their negations feed the
    # decision machinery), probe skips raising samples as
    # outside-the-quantifier
    # set by _adjudicate_derive when a derive attempt came back
    # undecided/unliftable: the unknown Probe it WOULD have reported.
    # On route "best" it is kept while the claim falls through to the
    # probe stage, empirical evidence (holds or falsified) supersedes an
    # unknown, and this fallback is what the loop reports when probe
    # couldn't adjudicate either; on route "derive" it is the claim's
    # row (`_derive_alone`)

    # whether a derive proof spawns its float companion: "spawn",
    # "math_only" (the claim opted out with route derive:math_only), or
    # None (companions not asked for); the staged companion rides
    # `companion` until the orchestration loop emits it
    companion_mode: "str | None" = None
    companion: "Probe | None" = None
    # the point the staged companion's falsification names, {param: value}
    companion_witness: "dict | None" = None
    # the caller's explicit trials, which bound the companion's points too
    companion_budget: "int | None" = None
    # the point derive names when it falsifies the claim on the function
    # a wrapper that only catches wraps, `{name: number}`: the probe runs
    # the wrapper there first
    wrapped_witness: "dict | None" = None  # :draft
    # each bound parameter's missing-value resolution, `{param:
    # domain.MissingDefaults}`: the members the hole class stands for
    # and the spellings of absence, the values a listed sentinel is
    # realised as
    missing: dict = field(default_factory=dict)
    # the claim's own bindings completed from the annotations, which the
    # record's canonical text renders; the routes read `cj_domain`
    record_domain: dict = field(default_factory=dict)
    # the parameters the claim names without binding, completed from the
    # signature into `record_domain` for their holes and absence; the
    # record's text leaves them unbound
    implied: frozenset = frozenset()


def _claim_array_ranks(cj_domain: dict, fn, facts) -> dict:
    """Intent:
        The names a claim reads as vectors, matrices or tables,
        `{name: rank}` (`linalg.array_ranks`), from its merged domain,
        the function's signature markers and the parameters' runtime
        kinds.
    """
    shapes: dict = {}
    structures: dict = {}
    if fn is not None:
        from .types import shapes_from_signature, structures_from_signature
        try:
            shapes = shapes_from_signature(fn)
            structures = structures_from_signature(fn)
        except Exception:
            shapes, structures = {}, {}
    # a parameter the claim binds to numbers is a number, whatever its
    # marker says of that number
    structures = {p: props for p, props in structures.items()
                  if not _binds_numbers((cj_domain or {}).get(p))}
    return linalg.array_ranks(cj_domain, shapes,
                              getattr(facts, "param_kinds", None),
                              structures)


#: attributes of a table object (pandas, polars or Spark DataFrame) that
#: are not columns
_TABLE_ATTRIBUTES = frozenset({"T", "shape", "columns", "index", "values",
                               "iloc", "loc", "dtypes", "empty", "size",
                               "ndim", "schema", "height", "width", "rdd",
                               "na", "write", "sparkSession"})


def _table_columns(param: str, cj, facts) -> list:
    """Intent:
        The column names a table parameter is drawn with: every column
        the claim (statement and premises) or the function body reads
        as `param.name` or `param["name"]`, in the order first met,
        then every column the claim binds (`for param.name in ...`),
        or `["a", "b"]` when nothing names one.
    """
    trees = []
    for src in _claim_sides(cj) + [a for a in (cj.assuming or "",) if a]:
        text = re.sub(r"^\s*assuming\s+", "", str(src))
        try:
            trees.append(ast.parse(text, mode="eval"))
        except SyntaxError:
            continue
    if getattr(facts, "tree", None) is not None:
        trees.append(facts.tree)
    found: list = []
    for tree in trees:
        called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Attribute) and id(node) not in called \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id == param \
                    and not node.attr.startswith("_") \
                    and node.attr not in _TABLE_ATTRIBUTES:
                name = node.attr
            elif isinstance(node, ast.Subscript) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id == param \
                    and isinstance(node.slice, ast.Constant) \
                    and isinstance(node.slice.value, str):
                name = node.slice.value
            if name is not None and name not in found:
                found.append(name)
    for key in getattr(cj, "domain", None) or {}:
        head, dot, name = str(key).partition(".")
        if head == param and dot and name.isidentifier() \
                and not name.startswith("_") \
                and name not in _TABLE_ATTRIBUTES and name not in found:
            found.append(name)
    return found or ["a", "b"]


def _bound_for_arrays(callee):
    """Intent:
        A bound function as a vector or matrix claim calls it: a
        library function (numpy, scipy, pandas, polars) receives the
        claim's arrays as they are; any other Python function receives
        plain lists, realised through the runtime types its own
        signature names, or else its claims-file entry's
        `runtime_types:` declares. The result is read back as an array.
    """
    from . import _linalg_eval
    module = (getattr(callee, "__module__", "") or "").split(".", 1)[0]
    if module in ("numpy", "scipy", "pandas", "polars") \
            or not inspect.isfunction(callee):
        return _linalg_eval.law_callable(callee, plain_args=False)
    from types import SimpleNamespace

    from .compendium import declared_runtime_types
    from .runtime_types import calling, detect_parameters
    key = f"{getattr(callee, '__module__', '')}." \
          f"{getattr(callee, '__qualname__', '')}"
    declared = {str(k): str(v)
                for k, v in declared_runtime_types(key).items()}
    try:
        detected = detect_parameters(callee, declared or None)
    except Exception:
        detected = {}
    return _linalg_eval.law_callable(
        calling(callee, SimpleNamespace(runtime_types=detected)))


def _free_array(bound, resolver, trial_sizes: dict, env: dict, rng,
                specials) -> list:
    """Intent:
        A draw of a claim's own vector or matrix variable (`let b be
        R^n`): nested lists with one axis per dimension of its space,
        each element drawn from the space's element domain. A fixed
        size is that size; a dimension name the parameters carry takes
        this trial's size for it (drawn, or measured off an argument);
        any other name is a small random size.
    """
    sizes = []
    for d in bound.dims:
        if isinstance(d, int) or (isinstance(d, str) and d.isdigit()):
            sizes.append(int(d))
            continue
        name = resolver.canonical(d)
        size = trial_sizes.get(name)
        if size is None:
            anchor = resolver.anchor(name)
            if anchor is not None and anchor[0] in env:
                try:
                    size = resolver.measure(env[anchor[0]], anchor[1])
                except (IndexError, TypeError):
                    size = None
        sizes.append(size if size is not None else rng.randint(1, 5))

    def build(axis):
        if axis == len(sizes):
            return _synth("float", rng, bound, specials=specials)
        return [build(axis + 1) for _ in range(sizes[axis])]
    return build(0)


def _claim_sides(cj) -> list:
    """Every expression a claim's relation compares: both sides, and
    each link of a chained comparison."""
    sides = [cj.lhs, cj.rhs]
    for link in cj.links or ():
        sides += [link[0], link[2]]
    return [s for s in sides if s]


def _needs_language(cj, statement: str, note: str, error) -> "Probe":
    """The row for a claim naming a language nothing in this process
    serves: unknown, never falsified, with the package that adds the
    named languages (mathema-language) in the note and the gap in meta."""
    reason = getattr(error, "reason", None)  # :draft
    if reason is not None:
        return Probe(cj.name, statement, "skipped", route=None,
                     note=f"{note}; {reason}".lstrip("; "),
                     meta={"mathema.probe_gap": "language-unresolved"})
    return Probe(cj.name, statement, "unknown", route=None,
                 note=f"{note}; needs mathema-language: {error}".lstrip("; "),
                 meta={"mathema.probe_gap": "language-unresolved"})


def _validate_claim(cj, statement: str, note: str, facts,
                    domain: dict, fn=None) -> "Probe | _ClaimContext":
    """Intent:
        Everything checked before either evidence route runs: grammar
        membership, bare-reserved-name, ambiguous-differential and
        `raises(...)` call-arity misspecifications, the per-claim domain merge (inline
        quantifier wins over the function-level argument, literal-
        argument inference filling gaps), free-variable/parameter
        reconciliation, and unknown domain keys.

    Notes:
        Returns an early-skip `Probe` at the first check that fails
        (route `None`: no evidence mechanism ever engaged), or a
        `_ClaimContext` carrying the merged domain and the note text
        with any validation-stage inferences appended.
    """
    _KNOWN_RELATIONS = frozenset({"==", "~=", "!=", "<=", ">=", "<", ">",
                                  "=:=", "in", "not in",
                                  "raises"}) | routes.examine_predicates()
    if cj.relation not in _KNOWN_RELATIONS:
        # a malformed/unrecognized relation is a validation skip, caught
        # here before any evidence route, never dispatched into a
        # prover (which would report a misleading "unknown" instead)
        return Probe(cj.name, statement, "skipped", route=None,
                     note=note + f"; unrecognized relation {cj.relation!r}")
    if cj.grammar != GRAMMAR and not cj.grammar.startswith(GRAMMAR + "/"):
        # a `mathema/<dialect>` sub-grammar (e.g. `mathema/linalg`) is
        # this same parser in a matrix-aware mode and IS adjudicated; a
        # foreign grammar (`mathema.data`'s) is not adjudicate-able here.
        # not a failure to adjudicate; this claim simply isn't this
        # module's grammar (mathema.data's, say, mixed into the same
        # declared file/key). Verdict "skipped" (blocked, with the
        # reason right here), tagged in `meta`
        # so a caller sweeping many claims (cli.py's cmd_verify) can
        # tell "not adjudicated by this route" apart from a genuine
        # unverifiable claim instead of conflating the two into one
        # strict-mode failure count.
        return Probe(cj.name, statement, "skipped", route=None,
                     note=note + f"; grammar {cj.grammar!r} is not "
                          f"{GRAMMAR!r}, so mathema does not check it",
                     meta={"mathema.foreign_grammar": cj.grammar})
    param_set = set(facts.params)
    bare_reserved = (_find_bare_reserved_name(cj.lhs, param_set)
                    if cj.relation != "raises" else None) \
        or (_find_bare_reserved_name(cj.rhs, param_set)
            if cj.rhs and cj.relation != "raises" and cj.rhs_bound is None
            and cj.relation not in routes.examine_predicates() else None)
    if bare_reserved is not None:
        # a purely syntactic mistake (a recognized function's name
        # used as a plain value, not called, `f(x) == sin` typed
        # instead of `f(x) == sin(x)`), independent of which route
        # would otherwise adjudicate it, so caught once here rather
        # than separately, differently, by each route's own
        # internal error path.
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=f"{note}; {bare_reserved!r} is reserved for its "
                          f"call form ({bare_reserved}(...)), not usable as a "
                          f"plain value, likely a missing call")
    # names the grammar also knows resolve by fixed precedence, a
    # parameter always wins over the vocabulary, a bare pi/e keeps its
    # mathematical meaning, and the resolution is STATED whenever a
    # claim actually uses such a name, never applied silently
    claim_names: set = set()
    for src in (cj.lhs, cj.rhs):
        if not src:
            continue
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            continue
        # a norm's order (`norm(x, inf)`, the sugar's `||x||_inf`) is
        # not a bare name in the law, so it earns no constant note
        orders = {id(n.args[1]) for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id == "norm" and len(n.args) == 2
                  and isinstance(n.args[1], ast.Name)}
        claim_names |= {n.id for n in ast.walk(tree)
                        if isinstance(n, ast.Name) and id(n) not in orders}
    from ._math_vocab import _MATH_ATTRS
    from .grammar import reserved_names
    # a parameter shadowing a math constant (`pi`, `inf`) is noted once,
    # by `_shadowed_constants` with the spelling that still reaches the
    # constant, so those names are left out here
    vocab_names = (set(_MATH_ATTRS) | set(reserved_names()) | {"f"}) \
        - set(MATH_CONSTANTS)
    for name in sorted(claim_names & param_set & vocab_names):
        if name == "f":
            note = (f"{note}; 'f' names both the function under test and "
                    f"its own parameter here; a bare f reads as the "
                    f"parameter, f(...) as the call")
        else:
            note = (f"{note}; {name!r} here is f's own parameter, "
                    f"shadowing the grammar's {name}")
    for name in sorted((claim_names & set(_MATH_ATTRS))
                       - param_set - set(cj.domain or {})):
        note = f"{note}; bare {name!r} reads as the mathematical constant"
    for src in (cj.lhs, cj.rhs):
        # the security refusals (a dunder call, an attribute reach-in)
        # are facts about the claim's own text, not about either
        # route: caught here once so a best-route claim's derive
        # unknown can never outrank the refusal
        if not src:
            continue
        try:
            _validate(src, param_set, frozenset(cj.funcs or ()))
        except InvalidConjecture as e:
            if "disallowed" in str(e):
                return Probe(cj.name, statement, "skipped", route=None,
                             note=f"{note}; {e}")
    if fn is not None:
        # the TypeError a call that does not fit the signature raises
        # comes from the claim's own malformed text, never from the
        # function, so it can neither satisfy nor refute the claim
        sides = [cj.lhs] if cj.relation == "raises" else [cj.lhs, cj.rhs]
        try:
            pinned = frozenset(call_defaults(fn, cj)[1])
        except Exception:
            pinned = frozenset()
        for side in sides:
            mismatch = (_call_arity_mismatch(side, fn, param_set, pinned)
                        if side else None)
            if mismatch is not None:
                return Probe(cj.name, statement, "skipped:misspecified",
                             route=None, note=f"{note}; {mismatch}")
    if cj.relation == "raises" and fn is not None:
        if cj.rhs and _resolve_exception_type(cj.rhs, fn) is None:
            return Probe(cj.name, statement, "skipped:misspecified",
                         route=None,
                         note=f"{note}; unknown exception type "
                              f"{cj.rhs!r}: not a built-in exception, a "
                              f"dotted path to one, or a name on the "
                              f"module of {getattr(fn, '__name__', 'f')}")
    colliding = sorted(set(cj.ambiguous_diff_vars) & param_set)
    if colliding:
        # d(<expr>/d<var>)'s fraction sugar (grammar.
        # extract_diff_fraction_sugar) guessed a differentiation
        # variable by stripping a leading `d` off the literal
        # denominator name, if that literal name turns out to
        # also be a real parameter (a gibbs_free_energy(dh, t, ds)-
        # shaped function, say), the guess was never safe to make:
        # `d(expr/dh)` could mean either "divide by the real
        # parameter dh" or "differentiate with respect to h", and
        # only the function's own signature (known here, not at
        # parse time) can reveal the collision.
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=f"{note}; {colliding} could mean the real parameter "
                          f"or 'differentiate with respect to', "
                          f"d(expr/{colliding[0]}) is ambiguous here since "
                          f"{colliding[0]!r} is also a real parameter; use the "
                          f"explicit d(expr, {colliding[0][1:]}) form instead")
    cj_domain = {**domain, **cj.domain}   # inline quantifier wins
    from .runtime_types import SEQUENCE_KINDS as _SEQ_KINDS
    from .runtime_types import annotated_element as _annotated_element
    for p in cj.domain or {}:
        # an int annotation completes a binding that states no type to
        # the integers (`[0, 10]` on `n: int` is `[0, 10] : int`), the
        # elements' annotation a sequence's binding (`[0, 1]^n` on
        # `xs: list[int]` is `[0, 1]^n : int`)
        kind = facts.param_kinds.get(p)
        if kind in _SEQ_KINDS and _annotated_element(fn, p) == "int":
            kind = "[int]"
        cj_domain[p] = _int_completed(cj_domain[p], kind)
    inferred_domain = _inferred_literal_domain(cj.lhs, facts.params)
    if cj.rhs:
        for p, bounds in _inferred_literal_domain(cj.rhs, facts.params).items():
            inferred_domain.setdefault(p, bounds)
    # a parameter the claim also names (`f(xs, y0) == f(xs, 0) + y0`) is
    # quantified, so a literal passed for it elsewhere pins nothing
    named = _names_in_text(cj.lhs) | _names_in_text(cj.rhs or "")
    inferred_domain = {p: b for p, b in inferred_domain.items()
                       if p not in cj_domain and p not in named}
    cj_domain = {**inferred_domain, **cj_domain}
    if inferred_domain:
        note = (f"{note}; inferred "
               + ", ".join(f"{p}={v[0]:g}" for p, v in sorted(inferred_domain.items()))
               + " from the claim's own literal argument")
    # the domains the parameters' own annotations, defaults and guards
    # state (`parameter_domain_facts`, the one reading every route
    # uses): an int annotation the integers, a Literal/Enum/bool its
    # stated values, a flag default the two bools, a guard to a set that
    # set, a registered adaptor its language, a str annotation the type
    # of strings; each fills a gap only (a stated domain always wins) and
    # is rendered here explicitly, never silently. Only a parameter the
    # claim reads is a coordinate; one it fills with a literal, or
    # leaves at its default, has nothing to infer
    read = _names_in_claim(cj)
    # a predicate over the whole function (`is_defined(f)`) reads every
    # parameter, so a guard to a set leaves its set for each of them
    whole = (cj.relation in routes.examine_predicates()
             and (cj.lhs or "").strip() == "f" and "f" not in facts.params)
    stated = {p: fact for p, fact in parameter_domain_facts(fn, facts).items()
              if p not in cj_domain
              and (p in read or (whole and fact[1] == "guard"))}
    annotation_inferred = {p: b for p, (b, cat, _d) in stated.items() if cat == "int"}
    if annotation_inferred:
        cj_domain = {**annotation_inferred, **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(
                   f"{p} in Z"
                   for p in sorted(annotation_inferred))
               + " from its own "
               + "/".join(sorted({facts.param_kinds[p]
                                  for p in annotation_inferred}))
               + " annotation")
    # a complex annotation completes an unbound parameter to the
    # complex plane, as an int annotation does to the integers
    complex_inferred = sorted(p for p in facts.params
                              if facts.param_kinds.get(p) == "complex"
                              and p in read and p not in cj_domain)
    if complex_inferred:
        cj_domain = {**{p: "C" for p in complex_inferred}, **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(f"{p} in C" for p in complex_inferred)
               + " from its own complex annotation")
    element_inferred = _element_inferred(fn, facts, read, cj_domain)
    if element_inferred:
        cj_domain = {**{p: b for p, (b, _w, _t) in element_inferred.items()},
                     **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(f"{p} in {words} from its own {text} annotation"
                           for p, (_b, words, text)
                           in sorted(element_inferred.items())))
    receiver = _receiver_instances(fn, facts, cj_domain)
    receiver_draw = {receiver[0]: receiver[1]} if receiver is not None else {}
    if receiver is not None:
        note = (f"{note}; {receiver[0]} drawn as an instance of "
                f"{receiver[1].cls.__name__}")
    literal_inferred = {p: b for p, (b, cat, _d) in stated.items()
                        if cat == "stated_values"}
    if literal_inferred:
        cj_domain = {**literal_inferred, **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(
                   p + " in {"
                   + ", ".join(repr(v) for v in sorted(vals, key=repr)) + "}"
                   for p, vals in sorted(literal_inferred.items()))
               + " from its own annotation's stated values")
    flag_inferred = {p: (b, d) for p, (b, cat, d) in stated.items() if cat == "flag"}
    if flag_inferred:
        cj_domain = {**{p: b for p, (b, _d) in flag_inferred.items()}, **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(f"{p} in {{False, True}} from its default "
                           f"{default!r}"
                           for p, (_b, default) in sorted(flag_inferred.items())))
    # a guard to a set is the working domain the guard leaves (decision
    # A); the record states it as such. A raises claim asks about the
    # inputs the guard refuses, outside that set, so it keeps its own
    # domain
    if cj.relation not in ("raises", "excluded_outside_domain"):
        cj_domain = {**{p: b for p, (b, cat, _d) in stated.items() if cat == "guard"},
                     **cj_domain}
    adaptor_inferred = {p: (b, d) for p, (b, cat, d) in stated.items()
                        if cat == "adaptor"}
    if adaptor_inferred:
        from .domain import render_domain
        cj_domain = {**{p: b for p, (b, _d) in adaptor_inferred.items()},
                     **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(
                   f"{p} in {render_domain(b, ascii_mode=True)} from its own "
                   f"{hint_text} annotation (adaptor {adaptor})"
                   for p, (b, (adaptor, hint_text))
                   in sorted(adaptor_inferred.items())))
    text_inferred = {p: (b, d) for p, (b, cat, d) in stated.items() if cat == "text"}
    if text_inferred:
        from .domain import render_domain
        cj_domain = {**{p: b for p, (b, _d) in text_inferred.items()}, **cj_domain}
        note = (f"{note}; inferred "
               + ", ".join(
                   f"{p} in {render_domain(b, ascii_mode=True)} from its own "
                   f"{hint_text} annotation"
                   for p, (b, hint_text) in sorted(text_inferred.items())))
    # a real parameter no binding names is read over the working
    # domain f's own guards leave (decision A); the record states it. A
    # raises claim asks about the inputs the guards refuse, so it keeps
    # the whole domain
    if cj.relation not in ("raises", "excluded_outside_domain"):
        enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
        for p in facts.params:
            # a parameter `@enforce_domain` guards and nothing else binds
            # ranges over the enforced domain, which its other guards cut
            # further
            unbound = p not in cj_domain or (
                p in enforced and cj_domain[p] is enforced[p])
            if p in read and unbound:
                found = _unbound_working_bound(fn, facts, p)
                if found is not None and found[0] is not None:
                    cj_domain[p] = found[0]
    # canonical narrowing, at resolve time: the resolved domain IS the
    # canonical set (prover, records, and comparisons all use it); the
    # declared text stays the author's, and the collapse is rendered
    # here explicitly, never silently
    from .domain import bound_is_empty, canonical_bound, render_domain_bound
    for p, b in list(cj_domain.items()):
        canonical, declared_text = canonical_bound(b)
        if declared_text is not None:
            cj_domain[p] = canonical
            note = (f"{note}; {p}: declared {declared_text}, "
                    f"canonically {render_domain_bound(canonical)}")
    for p, b in cj_domain.items():
        # a reversed range is an empty domain: every claim over it is
        # vacuous, and adjudicating one as if it were real produces a
        # meaningless proof or a phantom falsification, refuse it
        # with the reason instead
        if isinstance(b, tuple) and not isinstance(b, frozenset) and len(b) == 2:
            try:
                lo, hi = float(b[0]), float(b[1])
            except (TypeError, ValueError):
                continue
            if lo > hi:
                return Probe(
                    cj.name, statement, "skipped:misspecified", route=None,
                    note=f"{note}; {p}'s declared range [{b[0]:g}, {b[1]:g}] "
                         f"is empty (the lower bound exceeds the upper), so "
                         f"every claim over it is vacuously true; state the "
                         f"intended bounds")
        if bound_is_empty(b):
            return Probe(
                cj.name, statement, "skipped:misspecified", route=None,
                note=f"{note}; {p}'s declared domain "
                     f"{render_domain_bound(b)} is empty (no value lies "
                     f"inside it), so every claim over it is vacuously "
                     f"true; state the intended bounds")
    free_var_collisions = sorted(set(cj.free_vars) & set(facts.params))
    if free_var_collisions:
        # `let name be bounds` (a free variable, no real parameter to
        # alias) and `for name in bounds` (a real parameter) share the
        # exact same underlying bound grammar, if the name declared
        # via `let` turns out to be a real parameter of this
        # particular fn anyway, that's harmless (cj_domain already
        # carries the same bound either way), so it adjudicates
        # exactly as if `for` had been used, just named explicitly
        # here rather than left for a reader to notice only by
        # comparing the claim's free_vars to fn's own signature.
        #
        # A real parameter's own kind (from its Python type
        # annotation, facts.param_kinds) is always the more
        # authoritative source of "what values are actually
        # possible" than a free variable's assumed-real default,
        # an int-typed [1, 100] and a float-typed [1, 100] aren't
        # close substitutes, one has 100 possible values and the
        # other infinitely many, so this isn't a cosmetic choice.
        # `Domain.explicit_type` (grammar.py) is the signal for
        # "assumed" vs "explicitly typed" here, whether the
        # binding's own text stated a type at all, independent of
        # its missing-value policy (missing-value inclusion/
        # exclusion no longer implies anything about whether a type
        # was stated, see grammar.py's own `parse_binding()`).
        # Assumed -> defer to the real kind (unwrap back to the
        # plain bound, exactly as an ordinary `for` binding would
        # carry it). Explicitly typed -> respect the deliberate
        # override, but only silently when it agrees with the real
        # kind; a disagreement (declaring an int-typed real float
        # parameter free, or vice versa) is flagged rather than left
        # for a reader to notice on their own.
        resolved = []
        for p in free_var_collisions:
            bound = cj_domain.get(p)
            explicit_type = isinstance(bound, Domain) and bound.explicit_type
            if isinstance(bound, Domain) and not explicit_type and len(bound.pieces) == 1:
                cj_domain[p] = bound.pieces[0]
                resolved.append(p)
            elif explicit_type:
                real_kind = facts.param_kinds.get(p)
                # facts.param_kinds' own vocabulary (analysis.py's
                # _param_kinds): "int"/"scalar"/"sequence"/"unknown".
                # Each base type maps to its own kind explicitly; a
                # type outside the table keeps its own name as the
                # kind, so a future type can disagree with a scalar
                # annotation instead of silently matching it.
                stated_kind = _stated_kind(bound)
                if not _kind_compatible(stated_kind, real_kind):
                    note = (f"{note}; let-declared free variable {p!r} states "
                           f"'{bound.base_type}' but the real parameter {p!r} "
                           f"is {real_kind!r}; the stated type is used as "
                           f"written, not silently reconciled")
        if resolved:
            note = (f"{note}; let-declared free variable(s) {resolved} "
                   f"match real parameter(s) of this function, deferred "
                   f"to the real parameter's own kind")
    ranks = _claim_array_ranks(cj_domain, fn, facts)
    complex_arrays = sorted(
        p for p, bound in cj_domain.items()
        if getattr(bound, "base_type", None) == "C"
        and getattr(bound, "dims", ()))
    if complex_arrays:
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=f"{note}; {', '.join(complex_arrays)} "
                          f"{'is' if len(complex_arrays) == 1 else 'are'} "
                          f"declared complex: matrices and vectors are "
                          f"real-only in this release")
    compared = list(cj.links or [(cj.lhs, cj.relation, cj.rhs)])
    premise = re.sub(r"^assuming\s+", "", (cj.assuming or "").strip())
    if premise and "-->" not in premise:
        for part in _split_top_and(premise):
            compared += [(a.lhs, a.relation, a.rhs)
                         for a in (_parse_assuming_links(part) or ())]
    for _lhs, _rel, _rhs in compared:
        refusal = linalg.matrix_ordering_reason(_rel, (_lhs, _rhs), ranks)
        if refusal is not None:
            return Probe(cj.name, statement, "skipped:misspecified",
                         route=None, note=f"{note}; {refusal}")
    complex_bound = {p for p, bound in cj_domain.items()
                     if bound == "C" or getattr(bound, "base_type", None) == "C"}
    ordered = _complex_ordered(cj, complex_bound, fn)
    if ordered:
        # the complex numbers have no order, so the claim is not well
        # formed, whether the binding is written or inferred
        relation, names = ordered
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=f"{note}; ordering ({relation}) has no meaning over "
                          f"the complex plane ({', '.join(names)} ⊂ ℂ): compare "
                          f"a real quantity instead, abs(...), re(...) or "
                          f"im(...), or z.real and z.imag on a parameter")
    from .domain import KNOWN_BASE_TYPES, LanguageRef
    language_bound = {p: b for p, b in cj_domain.items()
                      if getattr(b, "base_type", None) == "L"}
    if language_bound:
        # every language a binding names resolves once, up front, so an
        # unknown name refuses here on both routes with the vocabulary,
        # and the resolved source is stated beside the claim; a
        # language whose members are not what the real parameter takes
        # is flagged, and the stated language is used as written
        from .languages import UnknownLanguage, resolve
        resolved_sources = []
        for p, b in sorted(language_bound.items()):
            for piece in b.pieces:
                if not isinstance(piece, LanguageRef):
                    continue
                try:
                    language, source = resolve(piece)
                except UnknownLanguage as e:
                    return _needs_language(cj, statement, note, e)
                resolved_sources.append(f"{p} in L[{piece.text}] ({source})")
                real_kind = facts.param_kinds.get(p)
                if not _kind_compatible(language.kind, real_kind):
                    note = (f"{note}; {p} is quantified over "
                            f"L[{piece.text}], whose members are "
                            f"{language.kind} values, but the real "
                            f"parameter {p!r} is {real_kind!r}; the stated "
                            f"language is used as written")
        note = f"{note}; " + ", ".join(resolved_sources)
    if getattr(cj.rhs_bound, "base_type", None) == "L":
        # a membership's right-hand language resolves up front too
        from .languages import UnknownLanguage, resolve
        for piece in cj.rhs_bound.pieces:
            if isinstance(piece, LanguageRef):
                try:
                    resolve(piece)
                except UnknownLanguage as e:
                    return _needs_language(cj, statement, note, e)
    strange_types = sorted(
        f"{p} ({bound.base_type})" for p, bound in cj_domain.items()
        if getattr(bound, "base_type", None) not in (None, *KNOWN_BASE_TYPES))
    if strange_types:
        # an unknown domain base type must refuse loudly on BOTH routes:
        # sampling a default range for it would silently ignore the
        # declared restriction, the exact silently-wrong-answer class
        # the derive route already refuses via InvalidDomain
        return Probe(cj.name, statement, "skipped", route=None,
                     note=f"{note}; unknown domain base type for "
                          f"{', '.join(strange_types)}: known types are "
                          f"{sorted(KNOWN_BASE_TYPES)}")
    unknown_keys = sorted(
        k for k in set(cj_domain) - set(facts.params) - set(cj.free_vars)
        # a dotted key quantifies a bundled parameter's field
        # (`self.rate`, `cfg.a`); its root must be a real parameter
        if not ("." in k and k.split(".", 1)[0] in facts.params))
    if unknown_keys:
        # a mistyped domain/quantifier variable used to be silently
        # ignored, neither route ever cross-checked cj_domain's
        # own keys against facts.params, so the claim's declared
        # restriction just never applied, with nothing to say so:
        # a claim could come back holds/falsified against an
        # unintentionally-unrestricted sample instead of an honest
        # skip. Checked once here, before either route dispatches,
        # covers both the per-claim quantifier and the function-
        # level domain= argument, since both are already merged
        # into cj_domain above.
        return Probe(cj.name, statement, "skipped", route=None,
                     note=f"{note}; domain key(s) {unknown_keys} don't match "
                          f"any real parameter (real parameters: "
                          f"{list(facts.params)})")
    for p, kind in (facts.param_kinds or {}).items():
        listed = _tuple_members(cj_domain.get(p))
        if listed and kind in ("scalar", "int", "complex", "bool", "string"):
            return Probe(  # :draft
                cj.name, statement, "skipped:misspecified", route=None,
                note=(f"{note}; {p} takes one value ({kind}), and its set lists "
                      f"the tuple {listed[0]!r}: a tuple is a member only for a "
                      f"parameter that takes a tuple"))
    undeclared = _undeclared_names(cj, _declared_names(cj, cj_domain, facts, fn))
    if undeclared:
        name = undeclared[0]
        return Probe(
            cj.name, statement, "skipped:misspecified", route=None,
            note=(f"{note}; undeclared name {name!r}: it is not a parameter "
                  f"of the function, not bound by `for` or `let`, and not a "
                  f"known constant or function; declare it with `let`, "
                  f"for example `let {name} be [0, 1], ...`"
                  + (f" (also undeclared: {', '.join(undeclared[1:])})"
                     if len(undeclared) > 1 else "")),
            meta={"mathema.invalid_conjecture": True})
    completed, missing_notes, refusal, resolution = _complete_missing(cj, fn)
    if refusal is not None:
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=f"{note}; {refusal}")
    if missing_notes:
        note = f"{note}; " + "; ".join(missing_notes)
    implied, implied_resolution = _implied_bindings(
        cj, fn, {p: k for p, k in facts.param_kinds.items()
                 if p in facts.params and p not in cj_domain})
    return _ClaimContext(cj=cj, statement=statement, note=note.lstrip("; "),
                         cj_domain=cj_domain, extra=frozenset(cj.funcs),
                         missing={**implied_resolution, **resolution},
                         record_domain={**implied, **completed},
                         implied=frozenset(implied), receiver=receiver_draw)


def _admitted_scalar_points(ctx) -> list:
    """Intent:
        `[(param, word, value), ...]`: every missing value a scalar
        parameter's completed domain admits, realised with its
        resolution (`None` for absence, one value per hole member), in
        the order absence, then members; the points a proof's companion
        executes beside the domain's corners.
    """
    from .domain import (ABSENT, NO_ANNOTATION, _as_domain, _is_enumerated,
                         admitted, member, realise_sentinel)
    out: list = []
    for p, bound in (ctx.record_domain or {}).items():
        dom = _as_domain(bound)
        if not p.isidentifier() or dom.base_type == "L" or dom.dims \
                or _is_enumerated(dom):
            continue
        policy = ctx.missing.get(p, NO_ANNOTATION)
        absent, holes = admitted(dom, dom.policy)
        if absent:
            out += [(p, "None", v) for v in realise_sentinel(
                ABSENT, policy.members, policy.absence)]
        for h in holes:
            for word in (policy.members if h.member is None else (h.member,)):
                out += [(p, word, v) for v in realise_sentinel(member(word))]
    return out


def _an_ordinary_value(bound):
    """Intent:
        One value, not a missing one, that `bound` admits: a listed
        member, an interval's closed end or midpoint, else 0, 1 or -1
        when the bound admits it. `_NO_VALUE` when none of these is
        admitted. An unbound parameter (`None`) reads over the reals, so
        0.0.
    """
    from .domain import _as_domain, _Sentinel, domain_contains
    if bound is None:
        return 0.0
    dom = _as_domain(bound)
    candidates: list = []
    for piece in dom.pieces:
        if isinstance(piece, frozenset):
            candidates += sorted((v for v in piece
                                  if v is not None and not isinstance(v, _Sentinel)),
                                 key=repr)
        elif isinstance(piece, tuple) and len(piece) == 2:
            lo, hi = piece
            candidates += [lo, hi]
            if all(isinstance(v, (int, float)) and math.isfinite(v)
                   for v in (lo, hi)):
                candidates.append((lo + hi) / 2)
    candidates += [0.0, 1.0, -1.0]
    for value in candidates:
        if isinstance(value, float) and not math.isfinite(value):
            continue
        try:
            if domain_contains(value, bound):
                return value
        except Exception:
            continue
    return _NO_VALUE


_NO_VALUE = object()


def _all_plain_scalars(facts, cj_domain: dict) -> bool:
    """Whether every parameter is a single value: none is read as a
    sequence, a table or a matrix, and no bound gives one a shape."""
    from .domain import _as_domain
    kinds = getattr(facts, "param_kinds", None) or {}
    for p in facts.params:
        if kinds.get(p, "scalar") not in ("scalar", "unknown"):
            return False
        bound = (cj_domain or {}).get(p)
        try:
            if bound is not None and getattr(_as_domain(bound), "dims", ()):
                return False
        except Exception:
            return False
    return True


def _definedness_at_listed_missing(ctx, fn, facts, cj_domain: dict, proof):
    """Intent:
        A proven `is_defined`, or an undecided one with no premise over
        single-valued parameters, checked at every missing value its
        domain lists (`{1, None}`, `[0, 1] | absent`, `{nan}`):
        the body's raise region is read over the real numbers, so each
        listed value is run, every other parameter at one ordinary value
        of its domain. `disproven` with the first raising call as an
        executed witness. Otherwise an undecided `proof` comes back
        unchanged, and a proven one unchanged when nothing is listed,
        saying each listed value returned when every call returns, and
        `undecided` when a listed value cannot be run because some other
        parameter has no ordinary value to call it with.
    """
    from .domain import (ABSENT, NO_ANNOTATION, _as_domain, _member_sort_key,
                         _set_sentinels, realise_sentinel)
    from .gates import _fmt_point
    from .runtime_types import calling
    from .symbolic._proof_support import ProofResult
    listed: dict = {}
    for p in facts.params:
        bound = (cj_domain or {}).get(p)
        if bound is None:
            continue
        dom = _as_domain(bound)
        sentinels = set(_set_sentinels(dom))
        if dom.absent:
            sentinels.add(ABSENT)
        if not sentinels:
            continue
        policy = ctx.missing.get(p, NO_ANNOTATION)
        listed[p] = [v for s in sorted(sentinels, key=_member_sort_key)
                     for v in realise_sentinel(s, policy.members, policy.absence)]
    if not listed:
        return proof
    base = {p: _an_ordinary_value((cj_domain or {}).get(p)) for p in facts.params}
    run = calling(fn, facts, _declared_elements(cj_domain))
    from ._brute_force import _raised_at
    for p, values in listed.items():
        others = [q for q in facts.params if q != p and base[q] is _NO_VALUE]
        if others and proof.status != "proven":
            return proof
        if others:
            return ProofResult(
                "undecided",
                sketch=(f"is_defined: the domain lists missing values for "  # :draft
                        f"{p}, and no ordinary value of {', '.join(others)} "
                        f"was found to run them with"))
        for value in values:
            point = {**base, p: value}
            raised = _raised_at(run, facts, point)
            if raised is not None:
                where = _fmt_point(point, list(facts.params))
                return ProofResult(
                    "disproven",
                    sketch=(f"is_defined: the listed value {p} = {value!r} "  # :draft
                            f"was run, and f raised {raised}"),
                    counterexample=f"{where}: raised {raised}",
                    meta={"mathema.corroboration": "reproduced",
                          "mathema.witness_executed": True})
    if proof.status != "proven":
        return proof
    shown = ", ".join(f"{p} = {v!r}" for p, vs in listed.items() for v in vs)
    return ProofResult(
        proof.status,
        sketch=(f"{proof.sketch}; f returned at each listed missing "  # :draft
                f"value, run ({shown})"),
        counterexample=proof.counterexample, quantifier=proof.quantifier,
        meta=dict(proof.meta or {}))


def _listed_sentinels_fail(ctx, fn, facts, cj_domain: dict, bound_funcs,
                           assumption, statement: str, note: str) -> "Probe | None":
    """Intent:
        After a proof over the reals, the claim's own listed sentinels
        executed: every sentinel an enumerated binding lists
        (`{0.25, None}`, `{missing}`) belongs to the claim's point set,
        so the function is called at each, against the other
        parameters' values (`_listed_value_points`). A point where the
        relation fails falsifies the claim; a point where the function
        raises or gives no value is not judged here, the listed value is
        judged by its policy row. Returns a
        falsified `Probe` naming the first failing point, listed
        sentinels in the order absence, the class, then members; else a
        `Probe` carrying `meta["mathema.missing"]["tried"]`: `holds`
        on the route `derive:listed_value_sampled`, `n` the distinct
        listed-value points run, with a note saying what was run, when a
        listed value held at the domain's corners and drawn points of
        the other parameters rather than at every combination of them;
        `proven` otherwise, and when the claim cannot be evaluated at a
        point, its note then saying the listed value is judged by its
        policy row. None when the claim lists none.
    """
    from .domain import (ABSENT, NO_ANNOTATION, _as_domain, clause_admitted,
                         named_missing, realise_sentinel)

    from . import _brute_force
    from .domain import _sentinel_word
    from .gates import _fmt_point, _point_evaluator
    from .probing import _N_BASE
    from .runtime_types import calling
    listed: dict = {}
    on_policy: dict = {}
    for p, bound in (cj_domain or {}).items():
        dom = _as_domain(bound)
        if not p.isidentifier() or dom.base_type == "L" or dom.dims:
            continue
        policy = ctx.missing.get(p, NO_ANNOTATION)
        pinned = [s for s in clause_admitted(dom)
                  if _premise_names_value(assumption, p, s)]
        if pinned:
            # a value the type clause admits that a premise names
            # (`assuming x == None`) is a point of the claim
            dom = _dc_replace(dom, listed=tuple(dom.listed) + tuple(pinned))
            cj_domain = {**cj_domain, p: dom}
        sentinels = list(named_missing(dom, policy))
        for s in clause_admitted(dom):
            # a value the type clause admits is the policy's
            on_policy.setdefault(p, []).append(s)
        if p in on_policy:
            on_policy[p] = [(s, v) for s in on_policy[p]
                            for v in realise_sentinel(s, policy.members, policy.absence)]
        if not sentinels:
            continue
        listed[p] = [(s, v) for s in sentinels
                     for v in realise_sentinel(s, policy.members, policy.absence)]
    if on_policy:
        _run_for_policy_rows(ctx, fn, facts, cj_domain, bound_funcs, assumption,
                             on_policy)
    if not listed:
        return None
    deps = _point_evaluator(ctx.cj, calling(fn, facts, _declared_elements(cj_domain)),
                            facts, cj_domain,
                            bound_funcs, assumption)
    if deps is None:
        return _listed_values_not_run(ctx, fn, facts, cj_domain, listed, statement,
                                      bound_funcs, assumption)
    names = list(deps["names"])
    tried: dict = {}
    failures: list = []
    sampled: list = []
    notes: list = []
    mismatched: list = []
    left_out: dict = {}
    lowered = False
    distinct = 0
    for p, values in listed.items():
        if p not in names:
            continue
        others = [n for n in names if n != p]
        axes = _listed_value_axes(others, cj_domain, listed)
        of_others = f" of {', '.join(others)}" if others else ""  # :draft
        for sentinel, value in values:
            if _excluded_by_premise(ctx.cj, fn, facts, cj_domain, bound_funcs,
                                    assumption, names, p, value):
                continue
            tried.setdefault(p, []).append(repr(value))
            points, combinations, over, corners = _listed_value_points(
                deps, names, p, value, others, axes, listed)
            swept = combinations is None and axes is not None
            started = _listed_value_clock()
            run = held = 0
            stopped = failed = False
            classified: list = []
            for point in points:
                if swept and _listed_value_clock() - started \
                        > _brute_force._SWEEP_SECONDS:
                    stopped = True
                    break
                run += 1
                outcome = deps["evaluate"](point)
                # :draft
                if outcome is False:
                    rank = (0 if sentinel == ABSENT else 1 if sentinel.member is None
                            else 2)
                    failures.append((rank, point))
                    failed = True
                    break
                if outcome is True:
                    held += 1
                elif _at_named_value_of_another(point, p, listed):
                    # a point where a parameter named earlier sits at one
                    # of its own named values was judged in its turn
                    continue
                elif len(classified) < _N_BASE:
                    classified.append(point)
            if failed:
                continue
            distinct += run
            shown = _fmt_point({p: value}, [p])
            ran = _corners_and_draws(run, corners)
            if stopped:
                sampled.append(
                    # :draft
                    f"the sweep's time budget stopped the listed value {shown} "
                    f"after {run} of its {len(points)} points{of_others}, which "
                    f"held at {held}, which is evidence, not a proof")
            elif classified and (held == 0 or (judged := _listed_value_judged(
                    fn, facts, p, sentinel, shown, classified)).wrong is not None
                    or judged.left_out):
                # a point with no value is judged wherever it falls, also
                # where the value held at other points of the others
                outcome = judged if held else _listed_value_judged(
                    fn, facts, p, sentinel, shown, classified)
                if outcome.wrong is not None:
                    mismatched.append((outcome.wrong, outcome.text))
                    continue
                if outcome.left_out:
                    left_out.setdefault(p, []).append(_sentinel_word(
                        sentinel, ascii_mode=True))
                    lowered = lowered or outcome.lowers
                    if outcome.row is None:
                        notes.append(
                            # :draft
                            f"the listed value {shown} was run at {ran}{of_others}; "
                            f"{outcome.text}" if not swept else outcome.text)
                    else:
                        notes.append(
                            # :draft
                            (f"the listed value {shown} was run at {ran}{of_others} "
                             f"and {outcome.text}" if not swept else
                             f"the listed value {shown} {outcome.text.replace(' at each', '')}")
                            # :draft
                            + f", which no guard or stated row covers, so {shown} "
                              f"is left out of the domain and judged by the policy "
                              f"row {outcome.row}")
                elif not swept:
                    notes.append(
                        # :draft
                        f"the listed value {shown} was run at {ran}"
                        f"{of_others} and {outcome.text}")
            elif swept:
                continue
            elif combinations is not None:
                sampled.append(
                    # :draft
                    f"the {combinations} combinations{of_others} are over the "
                    f"sweep's {over} budget, so the listed value {shown} was "
                    f"run at {ran} of them and held at {held}, which is "
                    f"evidence, not a proof")
            else:
                sampled.append(
                    # :draft
                    f"the listed value {shown} was run at {ran}{of_others} "
                    f"and held at {held}, which is evidence, not a proof")
    from .probing import executed_missing, with_executed
    meta = with_executed({"mathema.missing": {"tried": tried}},
                         executed_missing(deps)) or {}
    if left_out:
        meta["mathema.listed_left_out"] = left_out
    if not failures and mismatched:
        point, text = mismatched[0]
        witness = _fmt_point(point, names)
        return Probe(ctx.cj.name, statement, "falsified", route="derive",
                     counterexample=witness, note=note,
                     # :draft
                     sketch=(f"the real members are proven, and at the claim's "
                             f"own listed point {witness} {text}"),
                     meta={**meta, "mathema.corroboration": "reproduced",
                           "mathema.witness_executed": True})
    if not failures:
        if sampled:
            return Probe(ctx.cj.name, statement, "holds", meta=meta,
                         n=distinct,
                         route="derive:listed_value_sampled",  # :draft
                         # :draft
                         note="the real points were derived; "
                              + "; ".join(sampled + notes))
        return Probe(ctx.cj.name, statement, "holds" if lowered else "proven",
                     meta=meta, note="; ".join(notes) or None)
    point = sorted(failures, key=lambda f: f[0])[0][1]
    witness = _fmt_point(point, names)
    from ._brute_force import _raised_at
    raised = _raised_at(calling(fn, facts, _declared_elements(ctx.cj_domain)),
                        facts, point)
    return Probe(ctx.cj.name, statement, "falsified", route="derive",
                 counterexample=witness, note=note,
                 sketch=(f"the real members are proven, and the claim's own "
                         f"listed point {witness} fails"
                         + (f": the function raised {raised}" if raised else "")),
                 meta={**meta, "mathema.corroboration": "reproduced",
                       "mathema.witness_executed": True})


def _listed_result_not_admitted(ctx, fn, facts) -> "Probe | None":
    """Intent:
        A falsified `Probe` for a claim no route decided, when at one of
        the missing values it names f returns None or nan, which its
        return annotation does not admit; the other parameters at a
        point inside their domains, the point one the claim's premises
        admit. A method bound to an instance or a class is called
        without its receiver. None otherwise.
    """
    from .domain import NO_ANNOTATION, _as_domain, named_missing, realise_sentinel
    from .gates import _fmt_point
    from .symbolic._prove import _call_parameters
    called = _call_parameters(fn, list(facts.params))
    assumption = [(a.lhs, a.relation, a.rhs) for a in ctx.assumption or []]
    bound_funcs = _bound_callables(ctx.cj)
    admits = _premise_admits(ctx.cj, fn, facts, ctx.cj_domain or {}, bound_funcs,
                             assumption, called)
    if admits is None:
        return None
    for p, bound in (ctx.cj_domain or {}).items():
        if p not in called:
            continue
        try:
            dom = _as_domain(bound)
        except Exception:
            continue
        if dom.base_type == "L" or dom.dims:
            continue
        policy = ctx.missing.get(p, NO_ANNOTATION)
        base = {q: _listed_value_inside((ctx.cj_domain or {}).get(q))
                for q in called if q != p}
        for sentinel in named_missing(dom, policy):
            for value in realise_sentinel(sentinel, policy.members, policy.absence):
                point = {**base, p: value}
                if not admits(point):
                    continue
                try:
                    result = _call_by_name(fn, point)
                except Exception:
                    continue
                if not (result is None or (isinstance(result, float)
                                           and result != result)):
                    continue
                shown = _fmt_point({p: value}, [p])
                outcome = _listed_value_judged(fn, facts, p, sentinel, shown, [point])
                if outcome.wrong is None:
                    continue
                witness = _fmt_point(point, called)
                said = f"at {witness} {outcome.text}"  # :draft
                return Probe(ctx.cj.name, ctx.statement, "falsified", route="derive",
                             counterexample=witness, note=said, sketch=said,
                             meta={"mathema.corroboration": "reproduced",
                                   "mathema.witness_executed": True})
    return None


def _has_ordinary_values(bound) -> bool:
    """Intent:
        Whether a binding admits a value other than a missing one: an
        interval, a named type, or a set with a member that is not a
        sentinel.
    """
    from .domain import _as_domain, _sentinel_piece
    try:
        dom = _as_domain(bound)
    except Exception:
        return True
    return any(not _sentinel_piece(piece) and not (
        isinstance(piece, frozenset) and all(_is_sentinel_or_none(v) for v in piece))
        for piece in dom.pieces) or (not dom.pieces and dom.base_type != "L")


def _is_sentinel_or_none(value) -> bool:
    from .domain import is_sentinel
    return value is None or is_sentinel(value)


def _at_named_value_of_another(point: dict, p: str, listed: dict) -> bool:
    """Intent:
        Whether some parameter of `point` named before `p` sits at one of
        its own named missing values (`listed`, as
        `_listed_sentinels_fail` builds it), so the point is judged in
        that parameter's turn. A point where several parameters sit at
        their named values (`x = None, y = None`) is judged once, in the
        turn of the first of them.
    """
    for q, values in (listed or {}).items():
        if q == p:
            return False
        if q not in point:
            continue
        here = repr(point[q])
        if any(repr(v) == here for _s, v in values):
            return True
    return False


def _restates_missing_defaults(dom, defaults) -> bool:  # :draft
    """Intent:
        `domain.restates_missing_defaults`.
    """
    from .domain import restates_missing_defaults
    return restates_missing_defaults(dom, defaults)


def _listed_value_clock() -> float:
    """Intent:
        The seconds clock a listed value's sweep reads for its time
        budget (`time.perf_counter`).
    """
    import time
    return time.perf_counter()


def _listed_value_axes(others: list, cj_domain: dict, listed: dict) -> "list | None":
    """Intent:
        Each of the `others` parameters' values, one list per parameter
        (`[]` when there are none), when each is bound to a finite set:
        its members, then the sentinels it lists (`listed`, as
        `_listed_sentinels_fail` builds it). None when some parameter is
        not finite, its own listed values aside.
    """
    from .domain import _member_sort_key
    axes = []
    for n in others:
        bound = (cj_domain or {}).get(n)
        members = _finite_members(bound)
        if members is None and (n not in listed or _has_ordinary_values(bound)):
            return None
        axes.append(sorted(members or (), key=_member_sort_key)
                    + [v for _s, v in listed.get(n, ())])
    return axes


def _listed_value_points(deps, names: list, p: str, value, others: list,
                         axes, listed: "dict | None" = None) -> tuple:
    """Intent:
        `(points, combinations, over, corners)`: the points a listed value `value` of
        `p` is run at, each one the domain and the claim's assumptions
        admit, its coordinates in `names` order. Every combination of
        `axes` when the other parameters are all finite and the
        combinations fit the brute-force point budget and, by a timed
        estimate of a few points, `_brute_force._SWEEP_SECONDS`;
        `combinations` is then None. Otherwise the domain's corners
        followed by `probing._N_BASE` draws of the other parameters from
        `deps["sample"]` with the sampler's fixed seed, then the corners
        with each other parameter at each of its own named values
        (`listed`, as `_listed_sentinels_fail` builds it); `combinations`
        is the number of combinations of finite `axes` that were over
        the budget, else None, and `over` names the budget, `point` or
        `time`. Points are distinct; `corners` is how many of the first
        points are the domain's corners.
    """
    import itertools
    import math
    import random

    from . import _brute_force
    from ._sampling import _RNG_SEED
    from .probing import _N_BASE

    def ordered(point: dict) -> dict:
        return {n: point[n] for n in names if n in point}
    combinations = None
    over = "point"
    if axes is not None:
        combinations = math.prod(len(a) for a in axes)
        if combinations <= _brute_force.BRUTE_FORCE_POINT_BUDGET:
            over = "time"
            grid = [ordered({**dict(zip(others, combo)), p: value})
                    for combo in itertools.product(*axes)]
            points = [c for c in grid if deps["admits"](c)]
            trial = points[::max(1, len(points) // 5)][:5]
            started = _listed_value_clock()
            for pt in trial:
                try:
                    deps["evaluate"](pt)
                except Exception:
                    pass
            per_point = (_listed_value_clock() - started) / max(1, len(trial))
            if per_point * len(points) <= _brute_force._SWEEP_SECONDS:
                return points, None, None, 0
    rng = random.Random(_RNG_SEED)
    seen: set = set()

    def distinct(candidates: list) -> list:
        kept = []
        for c in candidates:
            key = tuple(repr(v) for v in c.values())
            if key not in seen and deps["admits"](c):
                seen.add(key)
                kept.append(c)
        return kept
    corners = distinct([ordered({**c, p: value}) for c in deps["corners"][:8]])
    drawn = distinct([ordered({**{n: deps["sample"](n, rng) for n in others},
                               p: value})
                      for _ in range(_N_BASE)])
    # each other parameter at each of its own named values, the rest at
    # the domain's corners
    named_others = distinct([ordered({**c, q: v, p: value})
                             for q, values in (listed or {}).items()
                             if q in others for _s, v in values
                             for c in deps["corners"][:8]])
    return (corners + drawn + named_others, combinations,
            over if combinations is not None else None, len(corners))


def _corners_and_draws(run: int, corners: int) -> str:
    """Intent:
        How many of the first `run` points of a listed value's plan
        were the domain's corners (the plan's first `corners` points)
        and how many were drawn: `4 corners and 130 drawn points`.
    """
    at_corners = min(run, corners)
    drawn = run - at_corners
    parts = []
    if at_corners:
        parts.append(f"{at_corners} corner" + ("s" if at_corners != 1 else ""))  # :draft
    if drawn or not parts:
        parts.append(f"{drawn} drawn point" + ("s" if drawn != 1 else ""))  # :draft
    return " and ".join(parts)


def _stated_policies(conjectures) -> tuple:
    """Intent:
        The policy each policy claim among `conjectures` states.
    """
    from .policy import parse_policy
    found = []
    for c in conjectures:
        if getattr(c, "relation", None) != "policy":
            continue
        stated = parse_policy(f"{c.lhs} {c.rhs}".strip())
        if stated is not None:
            found.append(stated)
    return tuple(found)


def _stated_raise(p: str, what: str, member, raised: str):
    """Intent:
        The stated policy row that says f raises `raised` (or any
        exception, when the row names none) for the `what` kind of `p`
        (`absent`, `missing`, with `member`), or None. A row with a
        premise covers only part of the inputs and is not read here. The
        rows are those of the claims being checked
        (`_empty_input.STATED`).
    """
    from ._empty_input import STATED
    for stated in _stated_policies(STATED.get()):
        if stated.kind == what and stated.parameter in (None, p) \
                and stated.member in (None, member) \
                and stated.behaviour == "raises" and not stated.premise \
                and stated.exception in (None, raised):
            return stated
    return None


def _judging_row(p: str, what: str, member) -> str:
    """Intent:
        The name of the policy row that judges the `what` kind of `p`
        (`absent`, `missing`, with `member`): the stated policy claim
        about it, when the claims being checked hold one with no
        premise, else the default row `what[p]`.
    """
    from ._empty_input import STATED
    from .policy import parse_policy
    for c in STATED.get() or ():
        if getattr(c, "relation", None) != "policy":
            continue
        stated = parse_policy(f"{c.lhs} {c.rhs}".strip())
        if stated is not None and stated.kind == what \
                and stated.parameter in (None, p) and stated.member in (None, member) \
                and not stated.premise:
            return c.name
    return f"{what}[{p}]"


class _ListedOutcome:
    """What the function did at a named missing value no run decided:
    `text` says it; `wrong` is the point where the result breaks the
    return annotation, else None; `left_out` whether the value leaves
    the printed domain; `lowers` whether that lowers a proof to holds;
    `row` the policy row that judges a raise nothing covers, else None."""

    def __init__(self, text, wrong=None, left_out=False, lowers=False, row=None):
        self.text, self.wrong = text, wrong
        self.left_out, self.lowers, self.row = left_out, lowers, row


def _listed_value_judged(fn, facts, p: str, sentinel, shown: str,
                         points: list) -> "_ListedOutcome":
    """Intent:
        Judge a named missing value at `points`, the points where the
        relation was not decided, by what the function did there. A
        None or nan result is judged against the return annotation: one
        that does not admit it gives the first such point as `wrong`;
        one it admits, or no annotation, leaves the value out of the
        printed domain. A raise leaves the value out of the printed
        domain: behind the function's own raising guard, or one a stated
        policy row says f raises, the note names the guard or the row;
        a raise nothing covers names the policy row (`row`) that judges
        it. A call that returned an ordinary value is said and left as
        it is. Each outcome at more than one kind of point is said with
        its count.
    """
    import inspect
    from collections import Counter

    from ._brute_force import _raised_at
    from ._missing_words import declared_optional_return
    from .policy import _guard_for, guard_policies
    from .runtime_types import calling
    call_fn = calling(fn, facts, ())
    counts: Counter = Counter()
    first: dict = {}
    for point in points:
        raised = _raised_at(call_fn, facts, point)
        if raised:
            kind = f"raised {raised}"
        else:
            try:
                value = _call_by_name(fn, point)
            except Exception:
                value = 0.0
            kind = ("returned None" if value is None else
                    "returned nan" if isinstance(value, float) and value != value
                    else "gave no value")
        counts[kind] += 1
        first.setdefault(kind, point)
    what = "absent" if sentinel.kind == "absent" else "missing"
    try:
        annotation = inspect.signature(fn).return_annotation
    except (TypeError, ValueError):
        annotation = inspect.Signature.empty
    declared = None
    if annotation is not inspect.Signature.empty:
        from ._annotation_text import annotation_text
        declared = annotation_text(annotation)

    def admitted(result: str) -> bool:
        if declared is None:
            return True
        if result == "None":
            return declared_optional_return(fn) is not None
        return "float" in declared or declared in ("Any", "object")
    for kind in sorted(counts):
        if kind.startswith("returned ") and not admitted(kind.split(" ", 1)[1]):
            # :draft
            return _ListedOutcome(f"f returned {kind.split(' ', 1)[1]}, which its "
                                  f"return type {declared} does not admit",
                                  wrong=first[kind])
    if "gave no value" in counts:
        if len(counts) == 1:
            return _ListedOutcome("gave no value at each")  # :draft
        return _ListedOutcome(", ".join(  # :draft
            f"{k.replace('returned ', 'gave ')} at {n}"
            for k, n in sorted(counts.items())))
    parts: list = []
    row = None
    many = len(counts) > 1
    results = [f"{k.split(' ', 1)[1]}" + (f" at {counts[k]}" if many else "")
               for k in sorted(counts) if k.startswith("returned ")]
    if results:
        parts.append(
            # :draft
            f"f returned {' and '.join(results)} there, and its return is not "
            f"annotated" if declared is None else
            # :draft
            f"f returned {' and '.join(results)} there, which its return type "
            f"{declared} admits")
    for kind in sorted(counts):
        if kind.startswith("returned "):
            continue
        raised = kind.split(" ", 1)[1]
        guard = _guard_for(guard_policies(facts), fn, p, what, sentinel.member)
        if guard is not None and guard[0] == "raises":
            # :draft
            parts.append(f"{shown} raises {raised}, from the guard on "
                         f"line {guard[2]} ({what}[{p}])")
            continue
        stated = _stated_raise(p, what, sentinel.member, raised)
        if stated is not None:
            from .policy import policy_text
            # :draft
            parts.append(f"{shown} raises {raised}, as the stated row "
                         f"{policy_text(stated)} says")
            continue
        row = _judging_row(p, what, sentinel.member)
        parts.append(f"raised {raised}")  # :draft
    if row is not None:
        raised_counts = [f"raised {k.split(' ', 1)[1]} at {counts[k]}"
                         for k in sorted(counts) if k.startswith("raised ")]
        text = (", ".join(parts[:1 if results else 0] + raised_counts) if many  # :draft
                else f"{parts[0]} at each")  # :draft
        return _ListedOutcome(text, left_out=True, row=row)
    returned = [part for part in parts if part.startswith("f returned ")]
    raised_parts = [part for part in parts if not part.startswith("f returned ")]
    text = "; ".join(
        ([f"{shown} is left out of the domain: " + returned[0]]  # :draft
         if returned else []) + raised_parts)
    return _ListedOutcome(text, left_out=True)


def _premise_names_value(assumption, p: str, sentinel) -> bool:
    """Intent:
        Whether a premise pins `p` to the missing value `sentinel` itself
        (`x == None`, `None == x`, `x == nan`), making that value a point
        of the claim.
    """
    from .domain import ABSENT
    word = "None" if sentinel == ABSENT else str(getattr(sentinel, "member", None) or "")
    if not word:
        return False
    for lhs, relation, rhs in assumption or ():
        sides = {str(lhs).strip(), str(rhs).strip()}
        if relation == "==" and sides == {p, word}:
            return True
    return False


def _run_for_policy_rows(ctx, fn, facts, cj_domain: dict, bound_funcs, assumption,
                         on_policy: dict) -> None:
    """Intent:
        Run each missing value a type clause admits (`on_policy`, `{param:
        [(sentinel, value), ...]}`) at the claim's points the premises
        admit: every combination of the other parameters when each is
        finite and they fit the brute-force budget, else one point inside
        their domains. What f does there is filed for the parameter's
        policy row (`policy.record_observed`), never judged against the
        claim.
    """
    from ._missing_words import value_shown
    from .domain import ABSENT
    from ._missing_policy import classify_call, keys_of, unseen_kinds
    from .policy import record_call, record_observed
    from .symbolic._prove import _call_parameters
    called = _call_parameters(fn, list(facts.params))
    admits = _premise_admits(ctx.cj, fn, facts, cj_domain, bound_funcs, assumption,
                             called)
    if admits is None:
        return
    for p, values in on_policy.items():
        if p not in called:
            continue
        others = [q for q in called if q != p]
        base = {q: _listed_value_inside((cj_domain or {}).get(q)) for q in others}
        grid = _raises_grid(others, cj_domain, {})
        for sentinel, value in values:
            plan = ([{**dict(zip(others, combo)), p: value} for combo in grid]
                    if grid is not None else [{**base, p: value}])
            kind = "absent" if sentinel == ABSENT else "missing"
            word = "None" if value is None else value_shown(value)
            for point in plan:
                if not admits(point):
                    continue
                out, raised = _called_at(fn, point)
                present = None
                if raised:
                    # a raise is f's answer to the missing value only
                    # where the same call with it present does not raise
                    at = {**point, p: _listed_value_inside((cj_domain or {}).get(p))}
                    present_out, present_raised = _called_at(fn, at)
                    if present_raised:
                        record_observed(p, kind, word,  # :draft
                                        f"raises {raised}, as it does with a "
                                        f"value present ({present_raised})")
                        continue
                    present = (at, present_out, None)
                record_observed(p, kind, word,
                                f"raises {raised}" if raised else  # :draft
                                f"returns {value_shown(out)}")  # :draft
                keys = keys_of(point)
                record_call(point, out, raised, keys=keys, present=present,
                            behaviour=classify_call(point, out, raised,
                                                    unseen_kinds(point, keys)))


def _called_at(fn, point: dict) -> tuple:
    """`(output, raised)`: f called at `point` by name, `raised` the name
    of the exception it raised, None when it returned."""
    try:
        return _call_by_name(fn, point), None
    except Exception as exc:
        return None, type(exc).__name__


def _premise_admits(cj, fn, facts, cj_domain: dict, bound_funcs, assumption,
                    params: list):
    """Intent:
        `admits(point)`: whether the claim's domain and its premises
        (`assumption`, `(lhs, relation, rhs)` triples) admit `point`, a
        mapping of the parameters `params` the call fills, read as the
        point evaluator reads them for a value claim. Every point is
        admitted when there is no premise; None when there is one and
        the evaluator cannot be built for this claim.
    """
    if not assumption:
        return lambda point: True
    from .gates import _point_evaluator
    from .runtime_types import calling
    call = f"f({', '.join(params)})"
    stand_in = _dc_replace(cj, relation="==", lhs=call, rhs=call, links=None)
    try:
        deps = _point_evaluator(stand_in, calling(fn, facts, _declared_elements(cj_domain)),
                                facts, cj_domain, bound_funcs, list(assumption))
    except Exception:
        return None
    return None if deps is None else deps["admits"]


def _premise_parameters(premise, params) -> set:
    """Intent:
        The parameters among `params` a premise triple names on either
        side; every one of them when a side does not parse.
    """
    import ast
    named: set = set()
    for side in (premise[0], premise[2]):
        try:
            tree = ast.parse(str(side), mode="eval")
        except SyntaxError:
            return set(params)
        named |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return named & set(params)


def _excluded_by_premise(cj, fn, facts, cj_domain: dict, bound_funcs, assumption,
                         params: list, p: str, value) -> bool:
    """Intent:
        Whether the premises that name no parameter but `p` refuse `p`
        at `value` (`assuming x != None` refuses x = None), so the value
        is no point of the claim whatever the other parameters are.
    """
    only = [a for a in assumption or () if _premise_parameters(a, params) <= {p}]
    if not only:
        return False
    admits = _premise_admits(cj, fn, facts, cj_domain, bound_funcs, only, params)
    return admits is not None and not admits({p: value})


def _listed_values_not_run(ctx, fn, facts, cj_domain: dict, listed: dict,
                           statement: str, bound_funcs=(), assumption=()) -> "Probe":
    """Intent:
        The outcome at the named missing values of a claim that cannot
        be evaluated at a point (a derivative, a raises claim): the
        function is called once at each, the other parameters at a
        point of their domains. A raises claim is falsified at a value
        where the call returns, or raises another exception than the one
        claimed; a raise of the claimed one keeps the value in the
        domain, the proof lowered to holds when other parameters were
        fixed at one point, unless nothing reads the listed parameter
        (`_unread_parameters`), so its values change nothing the proof
        covers. A method bound to an instance or a class is called
        without its receiver. Otherwise a None or nan result its return
        type does not admit falsifies at that value; where the function
        returns an ordinary number, on a branch derive did not read, the
        value leaves the printed domain and the proof over the real
        points is lowered to holds; else the proof stands, and the value
        is judged by its policy row and leaves the printed domain.
    """
    import math

    from ._missing_words import value_shown
    from .domain import _sentinel_word
    from .gates import _fmt_point
    from .symbolic._prove import _call_parameters, _unread_parameters
    # a method bound to an instance or a class holds its receiver, so the
    # call fills the parameters after it
    called = _call_parameters(fn, list(facts.params))
    raises = ctx.cj.relation == "raises"
    # a parameter the body never reads, past wrappers (read for the call
    # the claim writes) and domain guards that let each of its listed
    # values through, does not change what the call does: the proof over
    # the real points covers its listed values at every point of the
    # others
    unread: frozenset = frozenset()
    if raises:
        from .symbolic._base import call_keywords
        with call_keywords(ctx.cj.lhs):
            unread = _unread_parameters(fn, facts, cj_domain, missing=ctx.missing)
    expected = _resolve_exception_type(ctx.cj.rhs, fn) if raises and ctx.cj.rhs else None
    admits = _premise_admits(ctx.cj, fn, facts, cj_domain, bound_funcs, assumption,
                             called)
    left_out: dict = {}
    notes: list = []
    lowered = False
    for p, values in listed.items():
        if p not in called:
            continue
        base = {q: _listed_value_inside((cj_domain or {}).get(q))
                for q in called if q != p}
        others = [q for q in called if q != p]
        grid = _raises_grid(others, cj_domain, listed) if raises else None
        for sentinel, value in values:
            if _excluded_by_premise(ctx.cj, fn, facts, cj_domain, bound_funcs,
                                    assumption, called, p, value):
                continue
            shown = _fmt_point({p: value}, [p])
            if raises:
                # a raises claim is run at every combination of the
                # other parameters when each is finite, else at one
                # point of them and at each of their own named values;
                # only the points the premises admit are the claim's
                plan = ([{**dict(zip(others, combo)), p: value} for combo in grid]
                        if grid is not None else
                        [{**base, p: value}] + [{**base, q: v, p: value}
                                                for q, named in listed.items()
                                                if q in base for _s, v in named])
                plan = [pt for pt in plan if admits is not None and admits(pt)]
                if not plan:
                    lowered = True
                    # :draft
                    notes.append(f"the listed value {shown} was not run: the "
                                 f"premise is not read as admitting a point "
                                 f"it was to be run at")
                    continue
                failed = None
                for point in plan:
                    raised = None
                    try:
                        _call_by_name(fn, point)
                    except Exception as exc:
                        raised = exc
                    if raised is not None and (expected is None
                                               or isinstance(raised, expected)):
                        continue
                    failed = point, raised
                    break
                if failed is None:
                    lowered = lowered or (bool(base) and grid is None
                                          and p not in unread)
                    continue
                point, raised = failed
                result = None
                if raised is None:
                    try:
                        result = _call_by_name(fn, point)
                    except Exception as exc:
                        raised = exc
                witness = _fmt_point(point, called)
                # :draft
                said = (f"at {witness} f returned {value_shown(result)} instead of "
                        f"raising {ctx.cj.rhs}" if raised is None else
                        # :draft
                        f"at {witness} f raised {type(raised).__name__} instead of "
                        f"{ctx.cj.rhs}")
                return Probe(ctx.cj.name, statement, "falsified", route="derive",
                             counterexample=witness, note=said, sketch=said,
                             meta={"mathema.corroboration": "reproduced",
                                   "mathema.witness_executed": True})
            point = {**base, p: value}
            if admits is None or not admits(point):
                lowered = True
                # :draft
                notes.append(f"the listed value {shown} was not run: the premise "
                             f"is not read as admitting the point it was to be "
                             f"run at")
                continue
            raised = None
            try:
                result = _call_by_name(fn, point)
            except Exception as exc:
                raised, result = exc, None
            witness = _fmt_point(point, called)
            if raised is None and (result is None or (
                    isinstance(result, float) and result != result)):
                outcome = _listed_value_judged(fn, facts, p, sentinel, shown, [point])
                if outcome.wrong is not None:
                    said = f"at {witness} {outcome.text}"
                    return Probe(ctx.cj.name, statement, "falsified", route="derive",
                                 counterexample=witness, note=said, sketch=said,
                                 meta={"mathema.corroboration": "reproduced",
                                       "mathema.witness_executed": True})
            ordinary = (raised is None and isinstance(result, (int, float))
                        and not isinstance(result, bool) and math.isfinite(result))
            left_out.setdefault(p, []).append(_sentinel_word(sentinel, ascii_mode=True))
            if ordinary:
                lowered = True
                notes.append(
                    # :draft
                    f"f returns a value at {shown}, on a branch derive did not "
                    f"read, so {shown} is left out of the domain and the claim "
                    f"holds over the rest")
            else:
                what = "absent" if sentinel.kind == "absent" else "missing"
                # :draft
                notes.append(f"the listed value {shown} is judged by its policy row "
                             f"{_judging_row(p, what, sentinel.member)}")
    if raises and lowered and not left_out:
        notes.append(
            # :draft
            "the listed values raised as claimed at one point of the other "
            "parameters and at each of their named values, which is "
            "evidence, not a proof")
    return Probe(ctx.cj.name, statement, "holds" if lowered else "proven",
                 meta={"mathema.listed_named": _named_words(listed),  # :draft
                       **({"mathema.listed_left_out": left_out} if left_out else {})},
                 # :draft
                 note="the relation was derived over the real points; "
                      + "; ".join(notes) if notes else
                 "the relation was derived over the real points")


def link_claim_groups(probes: list) -> None:
    """Intent:
        Give each mathematics row that left a named missing value out of
        its printed domain (`meta["mathema.listed_left_out"]`) the
        policy rows that judge that value, under
        `meta["mathema.claim_group"]`: one entry per row, its name, its
        verdict and the value, so a policy row's verdict reaches the
        claim it was written in.
    """
    policy_rows = [p for p in probes if (p.meta or {}).get("mathema.policy")]
    for row in probes:
        left_out = dict((row.meta or {}).get("mathema.listed_left_out") or {})
        # a value a claim that is not run at a point (a raises claim, a
        # derivative) names and keeps is judged by the same rows
        for param, words in ((row.meta or {}).get("mathema.listed_named") or {}).items():
            left_out[param] = [*left_out.get(param, []),
                               *(w for w in words if w not in left_out.get(param, []))]
        group = []
        for param, words in left_out.items():
            for word in words:
                kind = "absent" if word == "absent" else "missing"
                shown = "None" if word == "absent" else word
                for other in policy_rows:
                    pol = other.meta["mathema.policy"]
                    if pol.get("kind") == kind and pol.get("parameter") in (None, param):
                        group.append({"row": other.name, "verdict": other.verdict,
                                      "value": f"{param} = {shown}"})
        if group:
            row.meta = {**row.meta, "mathema.claim_group": group}  # :draft


def grouped_verdict(verdict: str, meta: "dict | None") -> str:  # :draft
    """Intent:
        A claim row's verdict with its group read in: a proven or holds
        claim whose group (`meta["mathema.claim_group"]`) holds a
        falsified policy row is falsified, and one whose group holds an
        unknown row is unknown, as its headline reads.
    """
    if str(verdict).split(":", 1)[0] not in ("proven", "holds"):
        return verdict
    group = [e for e in (meta or {}).get("mathema.claim_group") or ()
             if isinstance(e, dict)]
    if any(e.get("verdict") == "falsified" for e in group):
        return "falsified"
    if any(str(e.get("verdict")).split(":", 1)[0] == "unknown" for e in group):
        return "unknown"
    return verdict


def _named_words(listed: dict) -> dict:
    """Intent:
        `{param: [word]}`: the words (`absent`, `nan`, `missing`) of the
        missing values each parameter's binding names (`listed`, as
        `_listed_sentinels_fail` builds it), each once.
    """
    from .domain import _sentinel_word
    out: dict = {}
    for p, values in (listed or {}).items():
        for sentinel, _value in values:
            word = _sentinel_word(sentinel, ascii_mode=True)
            if word not in out.setdefault(p, []):
                out[p].append(word)
    return out


def _raises_grid(others: list, cj_domain: dict, listed: dict) -> "list | None":
    """Intent:
        Every combination of the `others` parameters' values (each a
        finite set's members, then its own named values) as tuples in
        `others` order, when each is finite and the combinations fit
        the brute-force point budget; None otherwise.
    """
    import itertools
    import math

    from ._brute_force import BRUTE_FORCE_POINT_BUDGET
    axes = _listed_value_axes(others, cj_domain, listed)
    if axes is None or math.prod(len(a) for a in axes) > BRUTE_FORCE_POINT_BUDGET:
        return None
    return list(itertools.product(*axes))


def _listed_value_inside(bound):
    """Intent:
        One ordinary value inside a domain bound: a finite set's least
        member, an interval's midpoint, else 0.5.
    """
    members = _finite_members(bound)
    if members:
        from .domain import _member_sort_key
        return sorted(members, key=_member_sort_key)[0]
    interval = _guard_interval(bound) if bound is not None else None
    if interval is not None:
        return (interval[0] + interval[1]) / 2
    return 0.5


def _without_listed(bound, words: list):
    """Intent:
        `bound` with the named missing values `words` (`absent`, `nan`,
        `missing`) left out: a finite set's members removed, a domain's
        sentinel pieces removed and its absence cleared. Nothing is
        excluded in their place, so the domain names what remains and
        no more: `[0, 1] | {None}` without None is the plain `[0, 1]`,
        whose text reads back as a claim naming nothing.
    """
    from dataclasses import replace

    from .domain import Domain, _Sentinel, _sentinel_word

    def named(v) -> bool:
        if v is None:
            return "absent" in words
        if isinstance(v, float) and v != v:
            return "nan" in words
        return isinstance(v, _Sentinel) and _sentinel_word(v, ascii_mode=True) in words
    if isinstance(bound, frozenset):
        return frozenset(v for v in bound if not named(v))
    if not isinstance(bound, Domain):
        return bound
    pieces = []
    for piece in bound.pieces:
        if isinstance(piece, frozenset):
            piece = frozenset(v for v in piece if not named(v))
            if not piece:
                continue
        pieces.append(piece)
    out = replace(bound, pieces=tuple(pieces))
    if "absent" in words:
        out = replace(out, absent=False)
    return out


def _probe_with_listed_sentinels(probed: "Probe", listed: "Probe | None") -> "Probe":
    """Intent:
        A probe's holds with its named missing values judged
        (`_listed_sentinels_fail`) as a proof's are: falsified, on the
        probe route, at a listed point that fails or whose result its
        return type does not admit; else the holds carrying the
        outcome's meta (the values left out of the printed domain among
        it) and its note. The verdict is never raised above holds.
    """
    if listed is None:
        return probed
    if listed.verdict == "falsified":
        said = (listed.sketch or "").replace("the real members are proven, and ", "")
        return Probe(probed.name, probed.statement, "falsified", route="probe",
                     counterexample=listed.counterexample,
                     note=f"{probed.note or ''}; {said}".lstrip("; "),
                     meta={**(probed.meta or {}), **(listed.meta or {})})
    probed.meta = {**(probed.meta or {}), **(listed.meta or {})}
    note = (listed.note or "").replace("the real points were derived; ", "") \
        .replace("the relation was derived over the real points; ", "")
    if note:
        probed.note = f"{probed.note or ''}; {note}"
    return probed


def _with_listed_sentinels(proven: "Probe", listed: "Probe | None") -> "Probe":
    """Intent:
        A proof over the reals with its listed sentinels' outcome
        (`_listed_sentinels_fail`) applied: the falsified row when a
        listed point fails; else the proof carrying the outcome's meta
        and note, lowered to the outcome's `holds`, its route and its
        `n` when the listed values were run at a sample of points.
    """
    if listed is None:
        return proven
    if listed.verdict == "falsified":
        return listed
    proven.meta = {**(proven.meta or {}), **(listed.meta or {})}
    if listed.verdict == "holds":
        proven.verdict = "holds"
        if listed.route:
            proven.route, proven.n = listed.route, listed.n
    if listed.note:
        proven.note = f"{proven.note or ''}; {listed.note}"  # :draft
    return proven


def _container_holes(p: str, record, resolution: dict) -> tuple:
    """Intent:
        `(absent, holes)` for a container parameter: whether its
        completed domain admits the container itself absent, and the
        realised hole values its slots admit, one per member the
        resolution names (`[None, nan]` for a list).
    """
    from .domain import NO_ANNOTATION, _as_domain, admitted, member, realise_sentinel
    if record is None:
        return False, []
    dom = _as_domain(record)
    absent, admitted_holes = admitted(dom, dom.policy)
    policy = resolution.get(p, NO_ANNOTATION)
    words = [w for h in admitted_holes
             for w in (policy.members if h.member is None else (h.member,))]
    holes: list = []
    for w in dict.fromkeys(words):
        holes += realise_sentinel(member(w))
    return bool(absent), holes


def _admitted_container_points(ctx, facts, resolver=None) -> tuple:
    """Intent:
        `(points, holes)` for a proof's companion: `points` the floor of
        every vector, matrix and table parameter as `(param, word,
        value)`, `word` the hole member the value holds (`None` for the
        container absent, None for an item holding no hole), each built
        from a fixed small draw inside the element domain; `holes` the
        realised hole values each container's slots admit.

    Notes:
        `resolver`, the claim's `dimensions.DimResolver`, ties sizes: an
        axis whose dimension another axis shares, or that a binding
        fixes, takes its size at a domain corner
        (`DimResolver.corner_sizes`), and a vector on such an axis keeps
        that length in every floor item, so the value agrees with the
        corner it is executed beside.
    """
    import random as _random

    from . import _floor
    from ._missing_policy import keys_of
    from ._sampling import _RNG_SEED
    from .domain import domain_contains
    rng = _random.Random(_RNG_SEED)
    points: list = []
    holes_of: dict = {}
    tied = resolver.tied_keys() if resolver is not None else set()
    at_corner = resolver.corner_sizes() if resolver is not None else {}

    def tied_sizes(p, drawn):
        # each axis a tied dimension sizes at its corner size, the rest
        # as drawn
        if resolver is None:
            return tuple(drawn)
        return tuple(at_corner[resolver.key(p, a)]
                     if resolver.key(p, a) in tied else size
                     for a, size in enumerate(drawn))
    for p in facts.params:
        kind = facts.param_kinds.get(p, "unknown")
        bound = (ctx.cj_domain or {}).get(p)
        if kind not in SEQUENCE_KINDS and kind != "table":
            continue
        if bound is not None and getattr(bound, "base_type", None) == "L":
            continue
        absent, holes = _container_holes(p, (ctx.record_domain or {}).get(p),
                                         ctx.missing or {})
        try:
            admits_zero = bound is None or bool(domain_contains(0.0, bound))
        except Exception:
            admits_zero = False
        dims = tuple(getattr(bound, "dims", ()) or ())
        fixed = _floor.fixed_sizes(bound)
        if kind == "table":
            (length,) = tied_sizes(p, _floor.sizes(bound, rng, (3, 3)))
            columns = _table_columns(p, ctx.cj, facts)
            base = {c: [_synth("float", rng,
                               _column_bound((ctx.cj_domain or {}).get(f"{p}.{c}"), bound))
                        for _ in range(length)]
                    for c in columns}
            floor = _floor.table_floor(holes, absent=absent, column_holes=_column_holes(
                holes, {c: (ctx.cj_domain or {}).get(f"{p}.{c}") for c in columns}))
        elif len(dims) >= 2:
            square = len(set(dims[:2])) == 1
            n_rows, n_cols = _floor.sizes(bound, rng, (2, 2) if square else (2, 3), 2)
            if not square and fixed[1:2] == (None,):
                n_cols = 3
            n_rows, n_cols = tied_sizes(p, (n_rows, n_cols))
            base = [[_synth("float", rng, bound) for _ in range(n_cols)]
                    for _ in range(n_rows)]
            floor = _floor.matrix_floor(holes, admits_zero, absent=absent)
        else:
            (length,) = tied_sizes(p, _floor.sizes(bound, rng, (3, 3)))
            base = [_synth("float", rng, bound) for _ in range(length)]
            free = not any(fixed) and not (
                resolver is not None and p in resolver.shapes and any(
                    resolver.key(p, a) in tied
                    for a in range(resolver.shapes[p].ndim)))
            floor = _floor.vector_floor(holes, admits_zero,
                                        length_free=free, absent=absent)
        for item in floor:
            value = item(base)
            if value is None:
                continue
            if isinstance(value, _floor._Absent):
                points.append((p, "None", None))
                continue
            keys = keys_of({p: value})
            points.append((p, keys[0][2] if keys else None, value))
        if holes:
            holes_of[p] = holes
    return points, holes_of


def _column_bound(bound, table_bound):
    """The element domain a table column is drawn from: its own binding's
    element domain when the claim binds the column, else the table's."""
    if bound is None:
        return table_bound
    from dataclasses import replace as _replace
    if getattr(bound, "dims", ()):
        return _replace(bound, dims=())
    return bound


def _call_by_name(fn, point: dict, extra: "dict | None" = None):
    """`fn` called at the arguments `point` names, and `extra` for the
    parameters it does not: a positional-only parameter (`math.sqrt`'s
    `x`), or any argument of a callable with no signature, is passed by
    position in the point's order, the rest by name."""
    import inspect
    rest = {p: v for p, v in (extra or {}).items() if p not in point}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return _exits.call(fn, *point.values(), **rest)
    positional = [p for p, prm in params.items()
                  if prm.kind is inspect.Parameter.POSITIONAL_ONLY and p in point]
    return _exits.call(fn, *[point[p] for p in positional],
                       **{p: v for p, v in point.items() if p not in positional},
                       **rest)


def _refill_caller(fn_call, pins: "dict | None" = None):
    """`call_at(point, given)`: f called at its arguments by name, each
    argument the original call gave (`given`, its positional and keyword
    arguments) and the point does not name passed as given, and each
    pinned parameter at its pin, giving `(output, raised)`; for reading
    what f did with a hole by filling it."""
    import inspect

    def call_at(point: dict, given: "tuple | None" = None):
        extra = dict(pins or {})
        if given is not None:
            try:
                sig = inspect.signature(fn_call)
                named = {n for n, prm in sig.parameters.items()
                         if prm.kind not in (prm.VAR_POSITIONAL, prm.VAR_KEYWORD)}
                extra.update({n: v for n, v in sig.bind_partial(
                    *given[0], **given[1]).arguments.items() if n in named})
            except (TypeError, ValueError):
                pass
        try:
            return _call_by_name(fn_call, point, extra), None
        except Exception as exc:
            return None, type(exc).__name__
    return call_at


def _nan_filled(value, fill: float):
    """`value` with every nan in it replaced by `fill`: a float, a list,
    tuple or set (nested), or a float numpy array; anything else as it
    is."""
    import math
    if isinstance(value, float):
        return fill if math.isnan(value) else value
    if isinstance(value, (list, tuple, set, frozenset)):
        return type(value)(_nan_filled(v, fill) for v in value)
    if hasattr(value, "dtype") and getattr(value.dtype, "kind", "") == "f":
        import numpy as np
        return np.where(np.isnan(value), fill, value)
    return value


def _fill_value(bound):
    """Intent:
        An interior point of a parameter's domain (a container's element
        domain), for filling a hole whose argument holds no present value
        to read what f did with it: the midpoint of a bounded domain, one
        in from the finite end of a half-bounded one, 1.0 on the whole
        line, the smallest member of a finite set. None for a domain with
        no real value (a language, `{missing}` alone).
    """
    import math
    from dataclasses import replace as _replace

    from .domain import bound_to_sympy_set, domain_contains
    if bound is not None and getattr(bound, "base_type", None) in ("L", "S"):
        return None
    if bound is not None and getattr(bound, "dims", ()):
        bound = _replace(bound, dims=())
    if bound is None:
        return 1.0
    try:
        import sympy
        region = bound_to_sympy_set(bound)
        lo, hi = float(region.inf), float(region.sup)
        integral = bool(region.is_subset(sympy.S.Integers))
    except Exception:
        return None
    if math.isinf(lo) and math.isinf(hi):
        point = 1.0
    elif math.isinf(hi):
        point = lo + 1.0
    elif math.isinf(lo):
        point = hi - 1.0
    else:
        # the halves are added only where the sum of the ends
        # overflows, since halving a subnormal end rounds it
        point = (lo + hi) / 2.0
        if math.isinf(point):
            point = lo / 2.0 + hi / 2.0
    if integral:
        point = float(math.floor(point))
        for candidate in (point, point + 1.0, lo, hi):
            if domain_contains(int(candidate), bound):
                return int(candidate)
        return None
    if domain_contains(point, bound):
        return point
    return lo if domain_contains(lo, bound) else None


def _container_draws(p: str, kind: str, bound, record, resolution: dict,
                     resolver, shared: bool, structured: bool,
                     column_bounds: "dict | None" = None, reach=None,
                     distinct: bool = False):
    """Intent:
        The `_floor.ContainerDraws` of one vector, matrix or table
        parameter: its floor (the degenerate containers, every admitted
        hole member in it, and a vector's magnitude corners) and the
        holes its random draws carry; None
        for a parameter that is not a container, or one drawn from a
        language or with a structure a floor item would break.
        `column_bounds` holds a table's column bindings by column name.
        `reach`, the claim's resolved pseudo-infinity range when one
        applies, bounds the magnitude corners along unbounded ends.
        `distinct` gives a vector held as a set magnitude corners whose
        entries differ (`probing.sequence_corners`).
    """
    from . import _floor
    from .domain import domain_contains
    if bound is not None and getattr(bound, "base_type", None) == "L":
        return None
    shape = resolver.shapes.get(p)
    if kind == "table":
        form = "table"
    elif structured:
        return None
    elif shape is not None and shape.ndim >= 2:
        form = "mat"
    elif kind in SEQUENCE_KINDS or (shape is not None and shape.ndim == 1):
        form = "vec"
    else:
        return None
    absent, holes = _container_holes(p, record, resolution)
    try:
        admits_zero = bound is None or bool(domain_contains(0.0, bound))
    except Exception:
        admits_zero = False
    if form == "vec":
        from .probing import sequence_corners
        floor = _floor.vector_floor(holes, admits_zero, length_free=not shared,
                                    absent=absent)
        # the magnitude corners of the completed element range, after
        # the degenerate containers
        floor += _floor.corner_floor(
            sequence_corners(record if record is not None else bound,
                             reach=reach, distinct=distinct),
            length_free=not shared)
    elif form == "mat":
        floor = _floor.matrix_floor(holes, admits_zero, absent=absent)
    else:
        from .probing import sequence_corners
        column_holes = _column_holes(holes, column_bounds)
        floor = _floor.table_floor(holes, absent=absent,
                                   column_holes=column_holes)
        # each column meets the magnitude corners of the completed
        # element range, after the degenerate tables
        # a column the claim binds (`for df.r in [0, 1]^n`) meets the
        # corners of its own binding instead
        floor += _floor.table_corner_floor(
            sequence_corners(record if record is not None else bound,
                             reach=reach),
            {c: sequence_corners(_column_bound(b, None), reach=reach)
             for c, b in (column_bounds or {}).items()})
        return _floor.ContainerDraws(form, floor, holes, column_holes)
    return _floor.ContainerDraws(form, floor, holes)


def _set_element(bound) -> "str | None":
    """`str` or `bool` when a binding's elements are a finite set of
    strings only or of booleans only (holes and absence aside), else
    None."""
    from .domain import is_sentinel
    pieces = getattr(bound, "pieces", None)
    if not pieces or any(not isinstance(p, frozenset) for p in pieces):
        return None
    values = [v for p in pieces for v in p
              if v is not None and not is_sentinel(v)]
    for name, cls in (("bool", bool), ("str", str)):
        if values and all(isinstance(v, cls) for v in values):
            return name
    return None


def _named_infinite_points(cj) -> list:
    """Intent:
        The infinite points a claim names, as (parameter, value): an
        infinite member of a finite set it binds (`{0, inf}`), and an
        infinite closed end of an interval it writes (`[0, oo]`). An
        open end (`[0, oo)`) names no point, nor does a space of
        vectors or matrices or a language.
    """
    from .domain import _as_domain

    def infinite(v) -> bool:
        return isinstance(v, float) and math.isinf(v)

    named: list = []
    for p, bound in (cj.domain or {}).items():
        if isinstance(bound, list):
            bound = tuple(bound)
        try:
            dom = _as_domain(bound)
        except Exception:
            continue
        if dom.dims or dom.base_type == "L":
            continue
        for piece in dom.pieces:
            if isinstance(piece, frozenset):
                values = sorted(v for v in piece if infinite(v))
            elif isinstance(piece, tuple) and len(piece) == 2:
                values = [v for v, closed in (
                    (piece[0], getattr(piece, "closed_lo", True)),
                    (piece[1], getattr(piece, "closed_hi", True)))
                    if closed and infinite(v)]
            else:
                values = []
            named += [(p, v) for v in values
                      if v not in dom.excluded and (p, v) not in named]
    return named


def _named_point_refused(ctx: "_ClaimContext", fn, facts,
                         statement: str) -> "Probe | None":
    """Intent:
        The falsified row of a value claim that names an infinite point
        (`_named_infinite_points`) at which the function's own guard
        refuses the call, or None. The draws stand a finite reach in
        for an infinite end, so the named point itself is called here:
        a raise there by a `raise` of f's own body or by a mathema
        guard around it is the witness, with the exception named.

    Notes:
        Read only for a comparison with no premise, whose every call of
        f passes each parameter as itself; the other parameters take an
        ordinary value of their bounds. A call that returns, or raises
        from anything else, is left to the claim's ordinary reading.
    """
    from ._examine import _MATHEMA_DIR
    from .gates import _fmt_point
    from .runtime_types import calling
    ctx = _with_own_name_as_f(ctx, fn)
    cj = ctx.cj
    if (ctx.family is not None or cj.negated or cj.links or ctx.extra
            or ctx.assumption or ctx.assume_defined):
        return None
    if cj.relation == "raises":
        return _named_point_raise_missed(ctx, fn, facts, statement)
    if cj.relation not in _COMPARISON_RELATIONS:
        return None
    missed = _listed_missing_point_fails(ctx, fn, facts, statement)
    if missed is not None:
        return missed
    named = _named_infinite_points(cj)
    params = list(facts.params)
    if not named or not params:
        return None
    calls = 0
    for text in (cj.lhs, cj.rhs or "0"):
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError:
            return None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "f":
                calls += 1
                if node.keywords or [getattr(a, "id", None)
                                     for a in node.args] != params:
                    return None
    if not calls:
        return None
    run = calling(fn, facts, _declared_elements(ctx.cj_domain))
    for p, value in named:
        if p not in params:
            continue
        point = {q: value if q == p
                 else _an_ordinary_value((ctx.cj_domain or {}).get(q))
                 for q in params}
        if any(v is _NO_VALUE for v in point.values()):
            continue
        try:
            run(*[point[q] for q in params])
        except Exception as exc:
            tb = exc.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            raised_in = os.path.abspath(tb.tb_frame.f_code.co_filename) \
                if tb is not None else ""
            if not (deliberate_raise(exc, fn)
                    or raised_in.startswith(_MATHEMA_DIR + os.sep)):
                continue
            where = _fmt_point(point, params)
            name = _exits.exception_name(exc)
            return Probe(
                cj.name, statement, "falsified", route="probe",
                counterexample=(f"{where}: raised {name}, at a point the "  # :draft
                                f"claim names and f's own guard refuses"),
                note=ctx.note,
                meta={"mathema.corroboration": "reproduced",
                      "mathema.witness_executed": True})
    return None


def _listed_missing_members(bound, defaults=None) -> tuple:
    """Intent:
        The missing values a parameter's binding lists, as written: a
        member that is None, nan or a sentinel (`missing`, `absent`) of
        a finite set, and `absent` for a domain joined with it
        (`[0, 1] | absent`). Only values the claim names count
        (`domain.named_missing`, `defaults` the parameter's
        `MissingDefaults`): a value a type clause admits is the
        parameter's policy. Empty for a binding that lists none.
    """
    from .domain import ABSENT, _as_domain, is_sentinel, named_missing

    def missing(v) -> bool:
        return (v is None or is_sentinel(v)
                or (isinstance(v, float) and v != v))

    if isinstance(bound, (frozenset, set)):
        return tuple(v for v in bound if missing(v))
    if isinstance(bound, list):
        bound = tuple(bound)
    try:
        dom = _as_domain(bound)
    except Exception:
        return ()
    if dom.dims or dom.base_type == "L":
        return ()
    named = named_missing(dom, defaults)
    absent_named = ABSENT in named
    hole_named = any(s != ABSENT for s in named)
    found = [v for piece in dom.pieces if isinstance(piece, frozenset)
             for v in piece if missing(v)
             and (absent_named if (v is None or v == ABSENT) else hole_named)]
    if getattr(dom, "absent", False) and absent_named:
        found.append(ABSENT)
    return tuple(found)


def _ordinary_values(bound) -> "frozenset | None":
    """Intent:
        A few present values `bound` admits, to run beside a listed
        missing value: every member when the binding is finite and
        small, else the ends and midpoint of each finite interval and an
        ordinary value (`_an_ordinary_value`). None when it admits none
        of these.
    """
    from .domain import _as_domain, domain_contains, finite_members
    listed = _listed_missing_members(bound)
    members = finite_members(bound, 16)
    if members is not None:
        present = frozenset(v for v in members if v is not None
                            and not (isinstance(v, float) and v != v))
        return present or None
    values: set = set()
    try:
        dom = _as_domain(tuple(bound) if isinstance(bound, list) else bound)
        pieces = dom.pieces
    except Exception:
        pieces = ()
    for piece in pieces:
        if isinstance(piece, (tuple, list)) and len(piece) == 2 \
                and all(isinstance(v, (int, float)) and math.isfinite(v)
                        for v in piece):
            lo, hi = piece
            values.update((lo, (lo + hi) / 2, hi))
    ordinary = _an_ordinary_value(bound)
    if ordinary is not _NO_VALUE:
        values.add(ordinary)
    kept = frozenset(v for v in values
                     if v not in listed and _admits(bound, v, domain_contains))
    return kept or None


def _admits(bound, value, domain_contains) -> bool:
    """Whether `bound` admits `value`, False where it cannot say."""
    try:
        return bool(domain_contains(value, bound))
    except Exception:
        return False


def _listed_missing_point_fails(ctx: "_ClaimContext", fn, facts,
                                statement: str) -> "Probe | None":
    """Intent:
        The falsified row of a value claim at a missing value its
        domain lists (`_listed_missing_members`), or None. Each such
        value is run as a point the claim names: the parameter that
        lists it takes only its missing values, every other variable a
        few present values of its binding (`_ordinary_values`), and the
        claim is judged at each point exactly as a finite sweep judges
        it (`_brute_force.brute_force_proof`). A point where the claim
        fails, and holds with a present value in the missing value's
        place, is the witness.

    Notes:
        Read only where the whole domain is not one finite sweep, which
        the derive stage visits itself, and only as a falsifier: a
        sweep that finds no failure leaves the claim to its ordinary
        reading.
    """
    from ._brute_force import BRUTE_FORCE_POINT_BUDGET, _sweep_grid
    cj = ctx.cj
    domain = dict(ctx.cj_domain or {})
    if not domain or any(p not in domain for p in facts.params):
        return None
    listing = {p: _listed_missing_members(b, ctx.missing.get(p))
               for p, b in domain.items()}
    if not any(listing.values()):
        return None
    written = [p for p in facts.params if p in (cj.domain or {})]
    if _sweep_grid(written, domain, BRUTE_FORCE_POINT_BUDGET,
                   ctx.missing) is not None:
        return None
    from . import policy
    # these calls are filed in a batch of their own, so the check's
    # policy evidence is the check's own
    own_batch = policy._BATCH.set(policy.Batch())
    filed_under = policy._CLAIM.get()
    try:
        return _missing_point_sweeps(ctx, fn, facts, statement, domain,
                                     listing)
    finally:
        policy._CLAIM.set(filed_under)
        policy._BATCH.reset(own_batch)


def _missing_point_sweeps(ctx: "_ClaimContext", fn, facts, statement: str,
                          domain: dict, listing: dict) -> "Probe | None":
    """Intent:
        The sweeps of `_listed_missing_point_fails`: for each parameter
        that lists missing values (`listing`), the claim judged at those
        values beside a few present values of every other variable, and
        again with present values in their place. The falsified row at
        the first point that fails only at the missing value, or None.
    """
    from ._brute_force import brute_force_proof
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS, _with_timeout
    from .runtime_types import calling
    cj = ctx.cj
    for p, missing in listing.items():
        if not missing:
            continue
        restricted: dict = {p: frozenset(missing)}
        for q, bound in domain.items():
            if q == p:
                continue
            present = _ordinary_values(bound)
            if present is None:
                restricted = {}
                break
            restricted[q] = present
        if not restricted:
            continue
        try:
            swept = _with_timeout(
                lambda: brute_force_proof(cj, calling(fn, facts), facts,
                                          restricted, _bound_funcs_of(cj),
                                          resolution=ctx.missing),
                EXTENSIVE_TIMEOUT_SECONDS)
        except TimeoutError:
            continue
        if swept is None or swept.status != "disproven":
            continue
        at = dict(getattr(swept, "witness", None) or {})
        present = _ordinary_values(domain[p])
        if not at or present is None:
            continue
        beside = {**{q: frozenset([v]) for q, v in at.items() if q != p},
                  p: present}
        try:
            also = _with_timeout(
                lambda: brute_force_proof(cj, calling(fn, facts), facts,
                                          beside, _bound_funcs_of(cj),
                                          resolution=ctx.missing),
                EXTENSIVE_TIMEOUT_SECONDS)
        except TimeoutError:
            continue
        if also is None or also.status == "disproven":
            # the claim fails there with a present value too: the
            # missing value is not what fails it
            continue
        return Probe(
            cj.name, statement, "falsified", route="probe",
            counterexample=swept.counterexample,
            sketch=(f"{swept.sketch}; the point is at a missing value "  # :draft
                    f"the claim's domain lists").lstrip("; "),
            note=ctx.note,
            meta={"mathema.corroboration": "reproduced",
                  "mathema.witness_executed": True})
    return None


def _listed_infinite_members(cj) -> dict:
    """Intent:
        `{parameter: (infinity, ...)}` for every infinite member of a
        finite set the claim binds (`{1, inf}`, `{-inf}`). A closed
        infinite end of an interval (`[0, oo]`) is read over the reals
        on the mathematics row and run on the computation row, so it is
        not listed here.
    """
    from .domain import _as_domain
    listed: dict = {}
    for p, bound in (cj.domain or {}).items():
        try:
            dom = _as_domain(tuple(bound) if isinstance(bound, list) else bound)
        except Exception:
            continue
        if dom.dims or dom.base_type == "L":
            continue
        found = sorted({v for piece in dom.pieces if isinstance(piece, frozenset)
                        for v in piece if isinstance(v, float) and math.isinf(v)
                        and v not in dom.excluded})
        if found:
            listed[p] = tuple(found)
    return listed


def _listed_infinity_run(ctx: "_ClaimContext", fn, facts, statement: str,
                         listing: dict, assumption) -> "tuple":
    """Intent:
        `(falsified, ran)`: the claim run at each infinity its finite
        sets list (`listing`, from `_listed_infinite_members`), each
        listed value passed as itself beside a few present values of
        every other variable (`_ordinary_values`), and judged as a
        finite sweep judges a point (`_brute_force.brute_force_proof`).
        `falsified` is the falsified row at the first point that fails,
        else None; `ran` names the listed values a sweep visited
        without a failure.
    """
    from ._brute_force import brute_force_proof
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS, _with_timeout
    from .gates import _fmt_point
    from .runtime_types import calling
    cj = ctx.cj
    domain = dict(ctx.cj_domain or {})
    ran: list = []
    for p, values in listing.items():
        restricted: dict = {p: frozenset(values)}
        for q, bound in domain.items():
            if q == p:
                continue
            present = _ordinary_values(bound)
            if present is None:
                restricted = {}
                break
            restricted[q] = present
        if not restricted:
            continue
        try:
            swept = _with_timeout(
                lambda: brute_force_proof(cj, calling(fn, facts), facts,
                                          restricted, _bound_funcs_of(cj),
                                          assumption=assumption or [],
                                          resolution=ctx.missing),
                EXTENSIVE_TIMEOUT_SECONDS)
        except TimeoutError:
            continue
        if swept is None:
            # the sweep declined (an impure function, among others): the
            # points are run one by one, as a sweep judges each
            failed = _listed_points_evaluated(ctx, fn, facts, statement,
                                              restricted, assumption)
            if failed is not None:
                return failed, ran
            continue
        if swept.status == "disproven":
            return Probe(
                cj.name, statement, "falsified", route="probe",
                counterexample=swept.counterexample,
                sketch=(f"{swept.sketch}; the point is an infinity the "  # :draft
                        f"claim's domain lists").lstrip("; "),
                note=ctx.note,
                meta={"mathema.corroboration": "reproduced",
                      "mathema.witness_executed": True}), ran
        if swept.status == "proven":
            ran += [_fmt_point({p: v}, [p]) for v in values]
    return None, ran


def _listed_points_evaluated(ctx: "_ClaimContext", fn, facts, statement: str,
                             restricted: dict, assumption) -> "Probe | None":
    """Intent:
        The falsified row at the first point of `restricted` (each
        variable's few values) where the claim fails, judged by the
        point evaluator the probe uses, or None. The points are run
        until the sweep's time budget is spent.
    """
    from . import _brute_force
    import itertools

    from .gates import _fmt_point, _point_evaluator
    from .runtime_types import calling
    try:
        deps = _point_evaluator(
            ctx.cj, calling(fn, facts, _declared_elements(ctx.cj_domain)),
            facts, ctx.cj_domain, _bound_funcs_of(ctx.cj), assumption or [])
    except Exception:
        return None
    if deps is None:
        return None
    names = list(deps["names"])
    if any(n not in restricted for n in names):
        return None
    axes = [sorted(restricted[n], key=repr) for n in names]
    started = _listed_value_clock()
    for values in itertools.product(*axes):
        if _listed_value_clock() - started > _brute_force._SWEEP_SECONDS:
            return None
        point = dict(zip(names, values))
        if deps["evaluate"](point) is False:
            return Probe(
                ctx.cj.name, statement, "falsified", route="probe",
                counterexample=_fmt_point(point, names),
                sketch="the point is an infinity the claim's domain lists",  # :draft
                note=ctx.note,
                meta={"mathema.corroboration": "reproduced",
                      "mathema.witness_executed": True})
    return None


def _named_point_raise_missed(ctx: "_ClaimContext", fn, facts,
                              statement: str) -> "Probe | None":
    """Intent:
        The falsified row of a `raises(...)` claim at an infinite point
        its domain lists (`_named_infinite_points`), or None. The point
        is called as itself, each other variable of the claim taking an
        ordinary value of its bound: a call of f there that returns, or
        raises an exception other than the one claimed, is the witness.

    Notes:
        A call that raises the claimed exception, or an evaluation that
        fails before f is called, leaves the claim to its ordinary
        reading.
    """
    from .gates import _fmt_point
    from .runtime_types import calling
    cj = ctx.cj
    named = _named_infinite_points(cj)
    if not named:
        return None
    wanted = _resolve_exception_type(cj.rhs, fn) if cj.rhs else None
    if cj.rhs and wanted is None:
        return None
    try:
        code = compile(cj.lhs, "<raises>", "eval")
    except SyntaxError:
        return None
    order = {q: i for i, q in enumerate(facts.params)}
    variables = sorted((ctx.cj_domain or {}).keys(),
                       key=lambda q: order.get(q, len(order)))
    run = calling(fn, facts, _declared_elements(ctx.cj_domain))
    for p, value in named:
        point = {q: value if q == p
                 else _an_ordinary_value((ctx.cj_domain or {}).get(q))
                 for q in variables}
        if any(v is _NO_VALUE for v in point.values()):
            continue
        raised: list = []

        def tagged(*args, **kwargs):
            try:
                return run(*args, **kwargs)
            except Exception as exc:
                raised.append(exc)
                raise

        env = {**_SAFE_FUNCS, **MATH_CONSTANTS,
               **_bound_funcs_of(cj), "f": tagged, **point}
        where = _fmt_point(point, variables)
        try:
            returned = eval(code, {"__builtins__": {}}, env)
        except Exception:
            if not raised or wanted is None \
                    or isinstance(raised[0], wanted):
                continue
            outcome = (f"raised {_exits.exception_name(raised[0])}, "
                       f"claimed {cj.rhs}")
        else:
            if raised:
                continue
            outcome = f"returned {returned!r} instead of raising"
        return Probe(
            cj.name, statement, "falsified", route="probe",
            counterexample=f"{where}: {outcome}, at a point the claim names",  # :draft
            note=ctx.note,
            meta={"mathema.corroboration": "reproduced",
                  "mathema.witness_executed": True})
    return None


def _binds_numbers(bound) -> bool:
    """Intent:
        Whether a claim's binding of one parameter is a set of numbers:
        a real interval, a finite set that lists a number, or R, Z or N
        with no dimensions. False for no binding (a parameter read over
        its undeclared reach included), a space of vectors or matrices
        (`R^n`, `R^(n,n)`), and a language.
    """
    from .domain import _as_domain, is_sentinel
    if bound is None or getattr(bound, "bare", False):
        return False
    if isinstance(bound, list):
        bound = tuple(bound)
    try:
        dom = _as_domain(bound)
    except Exception:
        return False
    if dom.dims or dom.base_type not in ("R", "Z", "N"):
        return False

    def number(v) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    for piece in dom.pieces:
        if isinstance(piece, frozenset):
            members = [v for v in piece if not is_sentinel(v)]
            if not all(number(v) for v in members):
                return False
        elif not (isinstance(piece, tuple) and len(piece) == 2
                  and all(number(v) for v in piece)):
            return False
    return bool(dom.pieces) or dom.explicit_type or isinstance(bound, str)


def _declared_elements(cj_domain) -> dict:
    """Intent:
        The element types a claim's bindings declare for the calls'
        runtime types (`runtime_types.calling`): `{param: {"element":
        t}}` for a vector bound to a finite set of strings or booleans,
        `{param: {"columns": {column: t}}}` for such a table column
        binding (`for df.k in {"u", "v"}^n`).
    """
    out: dict = {}
    for key, bound in (cj_domain or {}).items():
        if not getattr(bound, "dims", ()):
            continue
        element = _set_element(bound)
        if element is None:
            continue
        head, dot, column = str(key).partition(".")
        if dot and column.isidentifier():
            out.setdefault(head, {}).setdefault("columns", {})[column] = element
        elif not dot and head.isidentifier():
            out.setdefault(head, {})["element"] = element
    return out


def _column_holes(holes: list, column_bounds: "dict | None") -> dict:
    """Intent:
        `{column: holes}` for each table column whose binding excludes
        some of the table's `holes`: the holes it still admits. A
        binding excluding the class (`\\ {missing}`) admits none, one
        excluding a member (`\\ {nan}`) every other.
    """
    from .domain import MISSING, member, member_of
    out: dict = {}
    for c, b in (column_bounds or {}).items():
        excluded = getattr(b, "excluded", None) or frozenset()
        kept = [h for h in holes
                if MISSING not in excluded
                and member(member_of(h) or "") not in excluded]
        if len(kept) < len(holes):
            out[c] = kept
    return out


def _asks_missing(cj) -> bool:
    """Whether a membership claim's right-hand side names a missing value
    (`in {missing}`, `in {nan}`, `in {None}`)."""
    from .domain import _as_domain, _set_sentinels
    bound = getattr(cj, "rhs_bound", None)
    if cj.relation not in ("in", "not in") or bound is None:
        return False
    try:
        return bool(_set_sentinels(_as_domain(bound)))
    except Exception:
        return False


def _lists_sentinel(bound) -> bool:
    """Whether a written binding lists a sentinel in a finite set (`{0.25,
    None}`, `{missing}`), the claim's own point rather than one its type
    admits."""
    from .domain import _as_domain, _is_enumerated, _set_sentinels
    if bound is None:
        return False
    try:
        dom = _as_domain(bound)
        return _is_enumerated(dom) and bool(_set_sentinels(dom))
    except Exception:
        return False


def _names_missing(bound, value, defaults=None) -> bool:
    """Whether a written binding names the missing value `value` in any
    spelling (`domain.names_missing_value`): `None` through a listed
    `None`, `| {None}` or `: float|absent`; a hole through a listed
    `nan`, `| {nan}` or `: float|nan`. A value only the annotation
    admits is not named, nor is one a type clause admits by restating
    the default of `defaults` (the parameter's `MissingDefaults`).
    """
    from .domain import names_missing_value
    from .probing import inputs_missing
    if bound is None or not inputs_missing([value]):
        return False
    return names_missing_value(bound, value, defaults)


def _missing_laps(rng, kinds: dict, cj_domain: dict, resolution: dict,
                  record_domain: "dict | None" = None,
                  signature: "dict | None" = None) -> dict:
    """Intent:
        `{param: _SpecialCycle}` for every parameter whose domain admits
        a sentinel: a finite set's listed sentinels, and for a scalar
        the sentinels its completed domain admits (a `float` slot's
        `nan`, an `Optional` parameter's `None`), each realised with the
        parameter's resolution (`None`, or its absence spellings, for
        absence; one value per member for the class), dispensed in
        order before any random draw. A vector's holes are drawn by the
        gap draws, not here. A mapping no binding names is drawn absent
        once when its annotation admits that (`signature`, the
        parameters' `types.missing_policy_from_signature`).
    """
    from .domain import (ABSENT, NO_ANNOTATION, _as_domain, _is_enumerated,
                         _member_sort_key, _set_sentinels, admitted,
                         realise_sentinel)
    from .probing import _SpecialCycle
    out: dict = {}
    waiting = 0
    for p, kind in kinds.items():
        bound = cj_domain.get(p)
        if bound is None:
            bound = (record_domain or {}).get(p)
        if bound is None:
            stated = (signature or {}).get(p)
            if kind == "dict" and stated is not None and stated.absent:
                values = realise_sentinel(ABSENT, stated.members, stated.absence)
                if values:
                    from ._sampling import WAIT
                    out[p] = _SpecialCycle(rng, values=[],
                                           first=[WAIT] * waiting + values)
                    waiting += len(values)
            continue
        dom = _as_domain(bound)
        if dom.dims:
            continue
        if dom.base_type == "L":
            # a language admits no hole of its own; an absence it admits
            # (`L[unicode] | {None}`) is drawn first
            record = _as_domain((record_domain or {}).get(p) or bound)
            if admitted(record, record.policy)[0] or getattr(dom, "absent", False):
                out[p] = _SpecialCycle(rng, values=[], first=[None])
            continue
        if _is_enumerated(dom):
            listed = sorted(set(_set_sentinels(dom)), key=_member_sort_key)
        elif (record_domain or {}).get(p) is not None \
                and kind not in (*SEQUENCE_KINDS, "dict", "table", "string"):
            record = _as_domain(record_domain[p])
            absent, holes = admitted(record, record.policy)
            listed = ([ABSENT] if absent else []) + sorted(set(holes),
                                                           key=_member_sort_key)
        else:
            continue
        if not listed:
            continue
        policy = resolution.get(p, NO_ANNOTATION)
        values = [v for s in listed
                  for v in realise_sentinel(s, policy.members, policy.absence)]
        if values:
            # each parameter's sentinels come after the ones before it,
            # so one missing input is drawn at a time
            from ._sampling import WAIT
            if _is_enumerated(dom):
                out[p] = _SpecialCycle(rng, values=[], first=values)
            else:
                out[p] = _SpecialCycle(rng, values=[], first=[WAIT] * waiting + values)
                waiting += len(values)
    return out


def _in_field_type(path: str, bound, cj_domain: dict):
    """Intent:
        A path binding's bound in the type of the field it reaches, when
        the root's language states that field as whole numbers (`o.qty
        in [1, 3]` over an int field reads `[1, 3] : int`); the bound
        unchanged otherwise, or when the bound states its own type.
    """
    import dataclasses

    from .domain import Domain, _as_domain
    if getattr(bound, "explicit_type", False):
        return bound
    plain_domain = (isinstance(bound, Domain) and bound.base_type == "R"
                    and not bound.dims)
    if not (isinstance(bound, tuple) or plain_domain):
        return bound
    root, _, rest = path.partition(".")
    if "[" in root:
        root, _, rest = path.partition("[")
        rest = "[" + rest
    fields = _language_field_bounds({root: cj_domain.get(root)}).get(root)
    if not fields:
        return bound
    try:
        field_bound = _path_bound(root, rest.lstrip("."), fields, {})
    except Exception:
        return bound
    base = getattr(_as_domain(field_bound), "base_type", None) \
        if field_bound is not None else None
    if base in ("Z", "N"):
        if isinstance(bound, Domain):
            return dataclasses.replace(bound, base_type="Z", explicit_type=True)
        return Domain(base_type="Z", pieces=(bound,), explicit_type=True)
    return bound


#: how a refusal names a slot type that holds no hole
_NO_HOLE_NAMES = {"str": "string"}


def _missing_record(domain: dict) -> dict:
    """Intent:
        What a record states about the missing values its bindings
        admit: `{"admitted": {param: {"absent": bool, "missing": [member,
        ...]}}}`; the route that executes a missing value adds what it
        tried.
        Empty when no binding admits one.
    """
    from .domain import _as_domain, admitted
    out: dict = {}
    tried: dict = {}
    for p, bound in (domain or {}).items():
        if not p.isidentifier():
            continue
        dom = _as_domain(bound)
        absent, holes = admitted(dom, dom.policy)
        if not absent and not holes:
            continue
        words = []
        for h in holes:
            words += list(dom.members) if h.member is None else [h.member]
        out[p] = {"absent": absent, "missing": list(dict.fromkeys(words))}
    if not out:
        return {}
    return {"admitted": out, **({"tried": tried} if tried else {})}


def _missing_means(admitted: dict, resolution: dict) -> str:
    """`missing for x (float) means nan`, one clause per parameter whose
    domain admits a hole, naming the slot type and its members."""
    parts = []
    for p, entry in admitted.items():
        members = entry.get("missing") or []
        if not members:
            continue
        slot = getattr(resolution.get(p), "slot_type", None) or "unannotated"
        words = (" or ".join(members) if len(members) <= 2
                 else ", ".join(members[:-1]) + " or " + members[-1])
        parts.append(f"missing for {p} ({slot}) means {words}")
    return "; ".join(parts)


def _annotation_words(fn, param: str) -> "str | None":
    """A parameter's annotation as it reads in source (`Optional[float]`),
    or None when it has none."""
    import inspect
    try:
        ann = inspect.signature(fn).parameters[param].annotation
    except (TypeError, ValueError, KeyError):
        return None
    if ann is inspect.Parameter.empty:
        return None
    from ._annotation_text import annotation_text
    return annotation_text(ann)


def _missing_origin(param: str, kind: str, written: dict, resolution: dict) -> str:
    """Who admitted a kind for a parameter: `listed` (a finite set the
    claim lists), `written` (a `|missing` or `|absent` the claim
    writes), `optional` (an `Optional` annotation), else `type`."""
    from .domain import _as_domain, _is_enumerated
    bound = written.get(param)
    if bound is not None:
        mine = [v for v in _written_sentinels(bound)
                if v.kind == kind and v not in getattr(bound, "excluded", ())]
        absent_written = kind == "absent" and bool(getattr(bound, "absent", False))
        if mine or absent_written:
            try:
                enumerated = _is_enumerated(_as_domain(bound))
            except Exception:
                enumerated = False
            return "listed" if enumerated else "written"
    policy = resolution.get(param)
    if kind == "absent" and policy is not None and policy.annotated and policy.absent:
        return "optional"
    return "type"


def _missing_told(missing: dict, written: dict, resolution: dict, fn) -> str:
    """Intent:
        One sentence per missing input the row executed: what the
        function did there. What to do about it is said once, on the
        policy row.
    """
    from ._missing_words import mixed_sentence
    said = missing.get("said") or {}
    behaviour = missing.get("behaviour") or {}
    mixed = missing.get("mixed") or {}
    raised_as = missing.get("raised") or {}
    parts = []
    returned = missing.get("returned") or {}
    if returned.get("absent") == "introduces":
        parts.append(f"f returns None at {returned.get('at')}, which its return type "
                     f"{returned.get('declared')} allows; that point has no value to "
                     f"compare, so it is recorded, not judged")
    for p, members in said.items():
        seen = behaviour.get(p, {})
        slot_type = getattr(resolution.get(p), "slot_type", "") or ""
        container = slot_type not in ("", "float", "complex", "datetime", "int",
                                      "bool", "str", "object", "unannotated")
        mixed_members = {m: mixed.get(p, {}).get(m, {}) for m, b in seen.items()
                         if b == "mixed"}
        if mixed_members:
            # a parameter treated more than one way is said once, by
            # behaviour, the member that differs named as the exception
            parts.append(mixed_sentence(p, mixed_members, raised_as.get(p, {}),
                                        _CONTAINER_NOUNS.get(slot_type, "container")
                                        if container else None))
        for member, sentence in members.items():
            if seen.get(member) == "mixed":
                continue
            parts.append(sentence)
    return "; ".join(parts)


#: what a note calls a container of each runtime type
_CONTAINER_NOUNS = {"pandas.Series": "series", "polars.Series": "series",
                    "numpy.ndarray": "array", "list": "list",
                    "pandas.DataFrame": "table", "polars.DataFrame": "table"}


def _renders(cj) -> bool:
    """Whether a conjecture has a canonical text."""
    from .spec import canonical_claim_text
    try:
        canonical_claim_text(cj)
    except Exception:
        return False
    return True


def _written_sentinels(bound) -> list:
    """Every sentinel a binding's own text wrote: admitted in a piece or
    a set, or excluded."""
    from .domain import is_sentinel
    found = [v for v in getattr(bound, "excluded", ()) if is_sentinel(v)]
    pieces = (bound,) if isinstance(bound, frozenset) else getattr(bound, "pieces", ())
    found += [v for piece in pieces if isinstance(piece, frozenset)
              for v in piece if is_sentinel(v)]
    return found


def _for_element_domain(defaults, bound):
    """Intent:
        The defaults with the hole members an element domain of that
        number type can hold: a real, integer or complex domain holds no
        `NaT`, which only a datetime slot holds, whatever the container.
    """
    from dataclasses import replace
    base = getattr(bound, "base_type", None) or (
        "R" if isinstance(bound, tuple) else None)
    if isinstance(bound, str):
        base = bound
    if base in ("R", "Z", "N", "C") and "NaT" in defaults.members \
            and defaults.slot_type != "datetime":
        return replace(defaults, members=tuple(m for m in defaults.members
                                               if m != "NaT"))
    return defaults


_IMPLIED_KINDS = frozenset({"scalar", "int", "sequence", "vec", "mat", "table"})


def _implied_bindings(cj, fn, kinds: dict) -> tuple:
    """Intent:
        `(completed, resolution)` for each parameter a claim names
        without binding it (`f(x) == 2*x + 1`): its domain completed from
        its annotation as `for x in R` (`for xs in R^n` for a container)
        would be, so the claim draws the holes and absence the signature
        admits. Only an annotated parameter of a number, container or
        table kind whose annotation admits a kind takes part; the claim's
        own text is not changed by it.
    """
    from .domain import Domain, complete
    from .types import missing_policy_from_signature
    if fn is None:
        return {}, {}
    names: set = set()
    calls = False
    for src in _claim_sides(cj) + [a for a in (cj.assuming or "",) if a]:
        text = re.sub(r"^\s*assuming\s+", "", str(src))
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError:
            continue
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        calls |= any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id == "f" for n in ast.walk(tree))
    if not calls:
        return {}, {}
    bound = set(cj.domain or {}) | set(cj.free_vars or ())
    policy = missing_policy_from_signature(fn)
    completed: dict = {}
    resolution: dict = {}
    for p, kind in kinds.items():
        defaults = policy.get(p)
        if p in bound or p not in names or kind not in _IMPLIED_KINDS \
                or defaults is None or not defaults.annotated \
                or not (defaults.absent or defaults.members):
            continue
        dims = () if kind in ("scalar", "int") else ("n",)
        written = Domain(base_type="R", explicit_type=True, dims=dims)
        defaults = _for_element_domain(defaults, written)
        completed[p] = complete(written, defaults)
        resolution[p] = defaults
    return completed, resolution


def _as_domain_or_none(bound):
    """A binding as a Domain, or None for no binding."""
    from .domain import _as_domain
    return None if bound is None else _as_domain(bound)


def _complex_ordered(cj, complex_names: set, fn=None) -> "tuple | None":
    """Intent:
        `(relation, names)` for the first ordering the claim states
        (`<`, `<=`, `>`, `>=`, a chain's links included) that compares a
        complex value: a side reading a parameter that ranges over C as
        a complex number (`z`, `z * 2`, `f(z)` where f is annotated to
        return a complex), the complex names it reads; None when every
        ordering compares real quantities (`abs(...)`, `re(...)`,
        `im(...)`, `.real`, `.imag`, or `f(z)` where f is annotated to
        return a real number) or f's result type is not stated (the
        values it returns decide).
    """
    if not complex_names:
        return None
    result = _result_kind(fn)
    links = list(cj.links or [(cj.lhs, cj.relation, cj.rhs)])
    for lhs, relation, rhs in links:
        if relation not in ("<=", ">=", "<", ">"):
            continue
        found: set = set()
        for text in (lhs, rhs):
            if not text:
                continue
            try:
                tree = ast.parse(str(text), mode="eval")
            except SyntaxError:
                continue
            found |= _complex_reads(tree, complex_names, result)
        if found:
            return relation, sorted(found)
    return None


def _result_kind(fn) -> "str | None":
    """`complex` or `real` by f's return annotation, None when it states
    neither."""
    try:
        ann = callable_signature(fn).return_annotation if fn is not None else None
    except (TypeError, ValueError):
        return None
    if ann in (complex, "complex"):
        return "complex"
    if ann in (float, int, bool, "float", "int", "bool"):
        return "real"
    return None


def _complex_reads(node, complex_names: set, result: "str | None" = None) -> set:
    """The names in `complex_names` an expression reads as complex
    numbers: outside `abs(...)`, `re(...)`, `im(...)`, `.real` and
    `.imag`, and outside a call of f unless f returns a complex
    (`result`)."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in ("abs", "Abs", "re", "im"):
        return set()
    if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
        return set()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "f" and result != "complex":
        return set()
    if isinstance(node, ast.Name):
        return {node.id} & complex_names
    out: set = set()
    for child in ast.iter_child_nodes(node):
        out |= _complex_reads(child, complex_names, result)
    return out


def _receiver_premises(fn, facts) -> list:
    """Intent:
        The premises a method's receiver satisfies by construction,
        `[(lhs, relation, rhs), ...]` over its fields
        (`_receivers.constructor_premises`): what its class's
        constructor admits. Empty for any other function, or a
        constructor that cannot be read that way.
    """
    from .runtime_types._receivers import constructor_premises, method_receiver
    receiver = method_receiver(fn)
    if receiver is None or not facts.params or facts.params[0] != receiver[0]:
        return []
    return constructor_premises(receiver[1], receiver[0]) or []


def _receiver_witness_held(gated: "Probe", proof, fn) -> "Probe":
    """Intent:
        A derive disproof held to the instances the receiver's class
        builds: when the witness sets fields of a method's receiver
        (`self.k = -1`) and the class builds an instance through a
        constructor of its own or a `__post_init__`, the instance is
        built with each same-named argument at the witness's value. A
        build the class refuses, or an instance whose fields differ from
        the witness (a constructor that transforms its argument), means
        the witness is no instance of the class: the disproof is not
        reproduced and the verdict is unknown with the reason. A
        certified disproof whose exact run did not reproduce it (verdict
        unknown) is given the same reason. Any other verdict or witness
        is returned as it is.
    """
    import dataclasses

    from .runtime_types._receivers import _own_init, constructor_kinds, method_receiver
    if gated.verdict != "falsified" and not (
            gated.verdict == "unknown"
            and "mathema.witness_exact_run" in (gated.meta or {})):
        return gated
    receiver = method_receiver(fn)
    witness = getattr(proof, "witness", None) or {}
    if receiver is None or not isinstance(witness, dict):
        return gated
    name, cls = receiver
    fields = {k[len(name) + 1:]: v for k, v in witness.items()
              if isinstance(k, str) and k.startswith(f"{name}.")}
    builds = (hasattr(cls, "__post_init__") if dataclasses.is_dataclass(cls)
              else _own_init(cls))
    if not fields or not builds:
        return gated
    if dataclasses.is_dataclass(cls):
        plan = [f.name for f in dataclasses.fields(cls) if f.init]
    else:
        plan = list(constructor_kinds(cls) or {})
    values = {a: fields[a] for a in plan if a in fields}
    shown = ", ".join(f"{name}.{k} = {v}" for k, v in fields.items())
    try:
        inst = cls(**values)
    except Exception as exc:
        reason = (f"{cls.__name__}({', '.join(f'{k}={v}' for k, v in values.items())})"
                  f" raises {type(exc).__name__}: the witness {shown} is no "
                  f"instance of {cls.__name__}")
    else:
        moved = [k for k, v in fields.items() if getattr(inst, k, object()) != v]
        if not moved:
            return gated
        reason = (f"{cls.__name__}'s constructor does not build an instance "
                  f"with {shown}")
    gated.verdict = "unknown"
    gated.counterexample = None
    gated.meta = {**(gated.meta or {}),
                  "mathema.corroboration": "uncorroborated"}
    gated.note = (f"{gated.note}; derive found this claim false at {shown}, "
                  f"but {reason}, so the disproof is not reproduced on any "
                  f"instance and the verdict stays unknown").lstrip("; ")
    return gated


def _receiver_instances(fn, facts, cj_domain: dict):
    """Intent:
        `(name, probing.Instances)` for an unbound method's receiver
        the claim does not bind itself: the instances of its class every
        route draws it as, each field inside the claim's binding of it
        (`for self.rate in [0, 1]`); None for any other function, or a
        receiver mathema has no way to draw.
    """
    from .probing import Instances
    from .runtime_types._receivers import method_receiver
    receiver = method_receiver(fn)
    if receiver is None or not facts.params or facts.params[0] != receiver[0] \
            or receiver[0] in cj_domain:
        return None
    bundle = _instance_bundles(fn, facts).get(receiver[0])
    if bundle is None:
        return None
    cls, fields = bundle
    kinds = tuple((f, _field_kind(cls, f)) for f in fields)
    bounds = tuple((f, cj_domain.get(f"{receiver[0]}.{f}")) for f in fields)
    return receiver[0], Instances(cls, kinds, bounds)


def _element_inferred(fn, facts, read, cj_domain: dict) -> dict:
    """Intent:
        `{param: (element domain, words, annotation text)}` for each
        sequence parameter the claim reads and nothing binds whose
        annotation states the type of its elements as `int`, `bool` or
        `str` (`list[int]`, `NDArray[np.int64]`): the integers, the two
        bools or the type of strings, an element range drawn at an
        independent length, as an `int`, `bool` or `str` annotation
        completes a scalar. `words` renders it (`Z^n`).
    """
    from .domain import Domain
    from .runtime_types import SEQUENCE_KINDS, annotated_element
    from .types import missing_policy_from_signature
    out: dict = {}
    candidates = [p for p in facts.params
                  if facts.param_kinds.get(p) in SEQUENCE_KINDS
                  and p in read and p not in cj_domain]
    if not candidates:
        return out
    policy = missing_policy_from_signature(fn)
    for p in candidates:
        element = annotated_element(fn, p)
        if element == "int":
            bound, words = "Z", "Z^n"
        elif element == "bool":
            bound, words = frozenset({False, True}), "{False, True}^n"
        elif element == "str":
            bound = Domain(base_type="S", explicit_type=True, clause=True)
            words = "S^n"
        else:
            continue
        defaults = policy.get(p)
        text = defaults.slot_type if defaults is not None else element
        out[p] = (bound, words, text)
    return out


def _complete_missing(cj, fn) -> tuple:
    """Intent:
        Each of the claim's own bindings completed from its parameter's
        annotation (`domain.complete`), with what the record says about
        it: `(completed, notes, refusal, resolution)`. `completed` maps
        every binding to its completed domain (the claim's canonical
        text renders it), `notes` states each resolution ("missing for
        x (float): nan") and where a written clause widens or narrows
        the annotation, `refusal` is the reason a binding cannot be
        adjudicated (the hole class listed on a string slot, which has
        no hole) or None, and `resolution` is `{param: MissingDefaults}`.
    """
    from .domain import (NO_ANNOTATION, PATH_DEFAULTS, MissingDefaults, admitted,
                         complete, is_sentinel)
    from .types import missing_policy_from_signature
    policy = missing_policy_from_signature(fn) if fn is not None else {}
    completed: dict = dict(cj.domain or {})
    notes: list = []
    resolution: dict = {}
    for p, bound in (cj.domain or {}).items():
        if "." in p or "[" in p:
            completed[p] = complete(_in_field_type(p, bound, cj.domain),
                                    PATH_DEFAULTS)
            continue
        # a claim's own constant (`let c be [-5, 5]`) is a number the
        # claim draws, never a value the function receives, so it admits
        # nothing missing
        defaults = (MissingDefaults(False, (), "constant", annotated=False)
                    if p in (cj.free_vars or ())
                    else policy.get(p, NO_ANNOTATION))
        defaults = _for_element_domain(defaults, bound)
        # a domain already completed carries the exclusions completion
        # added; only a binding's own text is checked for holes
        from .domain import ABSENT_UNSET, unset_refusal
        if ABSENT_UNSET in _written_sentinels(bound):
            # a call always passes a parameter
            return completed, notes, unset_refusal(p), resolution
        written_holes = [] if getattr(bound, "policy", None) is not None else [
            v for v in _written_sentinels(bound) if v.kind == "missing"]
        if written_holes and not defaults.members:
            # a hole written on a slot type that holds none
            what = _NO_HOLE_NAMES.get(defaults.slot_type, defaults.slot_type)
            article = "an" if what[:1] in "aeiou" else "a"
            return completed, notes, (f"{p} is {article} {what}, and {article} {what} "
                                      f"has no hole; to admit its absence write "
                                      f"`|absent`"), \
                resolution
        foreign = sorted({v.member for v in written_holes
                          if v.member is not None and v.member not in defaults.members})
        if foreign:
            return completed, notes, (
                f"a {defaults.slot_type} slot holds no {', '.join(foreign)}, so "
                f"{p} cannot hold it; its holes are "
                f"{', '.join(defaults.members)}"), resolution
        stated = _as_domain_or_none(bound)
        if defaults.annotated and stated is not None and stated.explicit_type:
            # a type the claim states wins over the annotation's, and the
            # record says which way it moves
            if defaults.slot_type == "int" and stated.base_type == "R":
                notes.append(f"the claim widens the type of {p} from int "
                             f"to the reals")
            elif defaults.slot_type.endswith("[int]") and stated.dims \
                    and stated.base_type == "R":
                notes.append(f"the claim widens the type of {p}'s elements "
                             f"from int to the reals")
            elif defaults.slot_type == "float" and stated.base_type in ("Z", "N"):
                notes.append(f"the claim narrows the type of {p} from float "
                             f"to the integers")
        bound = _int_completed(bound, defaults.slot_type
                               if defaults.annotated else None)
        done = complete(bound, defaults)
        completed[p] = done
        resolution[p] = defaults
        absent, holes = admitted(done)
        written = (getattr(bound, "explicit_type", False)
                   or getattr(bound, "absent", False)
                   or any(is_sentinel(v) for v in getattr(bound, "excluded", ()))
                   or any(is_sentinel(v) for piece in getattr(bound, "pieces", ())
                          if isinstance(piece, frozenset) for v in piece)
                   or (isinstance(bound, frozenset)
                       and any(is_sentinel(v) for v in bound)))
        if defaults.annotated and written:
            claim_holes = bool(holes)
            widens = ((absent and not defaults.absent)
                      or (claim_holes and not defaults.members))
            narrows = ((defaults.absent and not absent)
                       or (bool(defaults.members) and not claim_holes))
            enumerated = isinstance(bound, frozenset) or (
                not getattr(bound, "explicit_type", False)
                and all(isinstance(pc, frozenset)
                        for pc in getattr(bound, "pieces", ()) or (None,)))
            ann = _annotation_words(fn, p) or defaults.slot_type
            if widens:
                added = (f"{p} = None" if absent and not defaults.absent
                         else f"a missing {p}")
                notes.append(f"{added} is outside the type {ann}, and the claim adds it")
            elif narrows and not enumerated:
                lost = ("absence" if defaults.absent and not absent else "a missing value")
                gone = (f"{p} = None" if defaults.absent and not absent
                        else f"a missing {p}")
                notes.append(f"the claim excludes {lost}, which {p}'s type {ann} "
                             f"admits; the claim no longer covers {gone}")
    return completed, notes, None, resolution


def replace_proof(proof, status: str, sketch: str):
    """Intent:
        A ProofResult with its decision inverted for a not-form claim,
        keeping meta; the witness swaps roles (a counterexample to the
        positive claim is support for the negation, so it moves into
        the sketch rather than staying a counterexample).
    """
    from .symbolic._proof_support import ProofResult
    return ProofResult(status, sketch=sketch,
                       counterexample=(proof.sketch if status == "disproven" else None),
                       quantifier=proof.quantifier, meta=dict(proof.meta))


def _computation_line(ctx: "_ClaimContext", facts, meta) -> None:
    """Intent:
        Set the claim's computation line, `<name>[float]`, from a
        sweep's `_brute_force.COMPUTATION_WITNESS` (a point the claim
        holds at read exactly, which its float64 computation fails past
        the tolerance and float64's precision, reproduced in a child
        process): `falsified` with that witness, beside a mathematics
        line the exact reading decides. Nothing when the sweep has none.
    """
    from ._brute_force import COMPUTATION_WITNESS
    from .gates import companion_name, companion_representation
    from .records import delta_text
    found = (meta or {}).get(COMPUTATION_WITNESS)
    if not found:
        return
    descriptor, _rep, rep_word = companion_representation(
        ctx.cj_domain or {}, facts)
    unrun = found.get("not_reproduced")
    ctx.companion = Probe(
        companion_name(ctx.cj.name, descriptor), ctx.statement, "falsified",
        route="probe", counterexample=found["counterexample"],
        note=(((f"the {rep_word} computation of {ctx.cj.name} gives an "  # :draft
                f"infinity or a NaN at {found['at']}, where the claim "
                f"holds in exact arithmetic; ")
               if found["gap"] == float("inf") else
               (f"the {rep_word} computation of {ctx.cj.name} misses the "  # :draft
                f"claim by {delta_text(found['gap'])} at {found['at']}, "
                f"past the tolerance and {rep_word}'s precision there "
                f"({delta_text(found['precision'])}), where the claim holds "
                f"in exact arithmetic; "))
              + (f"uncorroborated: {unrun}" if unrun else  # :draft
                 "a run in a fresh child process reproduced it")),
        meta=({"mathema.not_reproduced": unrun} if unrun else
              {"mathema.corroboration": "reproduced",
               "mathema.reproduced_in": "a child process"})  # :draft
        | {"mathema.witness_executed": True})


def _beyond_precision_row(cj, statement: str, note: str,
                          swept) -> "Probe | None":
    """Intent:
        The `unknown` row of a sweep that ran every point where some
        point with no exact value missed the relation beyond float64's
        precision there (`_brute_force.BEYOND_PRECISION`): the sketch
        names the largest such miss and its point and offers `~=` with
        an ε that covers it. None for any other sweep.
    """
    from ._brute_force import BEYOND_PRECISION
    if swept is None or (swept.meta or {}).get(BEYOND_PRECISION) is None:
        return None
    return Probe(cj.name, statement, "unknown", route="derive:brute_force",
                 sketch=swept.sketch,
                 note=f"{note + '; ' if note else ''}{swept.sketch}",
                 meta={"mathema.derive_status": "undecided",
                       **_provenance_meta(swept)})


def _executed_disproof(proof, by_core: bool = True) -> bool:
    """Whether a disproof's witness is a call mathema ran
    (`corroboration.witness_was_run`; the route that gave it is
    mathema's own when `by_core`): the only disproof a negation is
    proven from."""
    return witness_was_run(proof.meta, by_core)


def _unexecuted_negation(proof, cj):
    """Intent:
        The not-form `cj` of a claim whose positive was disproven without
        an executed witness (a line read from the source, which may sit
        in a branch no call reaches): undecided, saying so, never proven.
    """
    from .symbolic._proof_support import ProofResult
    return ProofResult(
        "undecided",
        sketch=("the source shows a line where "  # :draft
                + (proof.counterexample or proof.sketch or "")
                + ", but no run reached it: `"
                + (cj.written or cj.raw) + "` is not proven"),
        meta=dict(proof.meta or {}))


def _witness_points(facts, cj_domain: dict, tests=()) -> list:
    """The points of `_witness_search`, without what it says of the
    budget."""
    return _witness_search(facts, cj_domain, tests)[0]


def _witness_search(facts, cj_domain: dict, tests=()) -> tuple:
    """Intent:
        `(points, short)`: a few points of the claim's domain to look
        for a witness at, in this order: every parameter at its bound's
        upper end, at its lower end, at its midpoint, and at one
        ordinary value (`_an_ordinary_value`), a parameter with no
        interval at its ordinary value throughout; then, for each
        number an `if` test in `tests` (sources) compares a parameter
        with (in a chained comparison, each number in the chain), that
        parameter at the number and at the float on each side of it,
        and for a bound over the integers at the integers around it,
        and for a bound that lists numbers at the listed numbers nearest
        it on each side, where its bound admits them; then each
        parameter at each
        missing value its bound admits (`domain.admitted`, realised:
        nan, None); then, for a bound over the integers, at a few small
        integers it admits; then each parameter at every number its
        bound lists (the members of a finite set), in order. No more
        than `WITNESS_POINTS` points. `short` is None when every point
        of that order is among them, else `(members tried, members
        listed, points in the order)`: the budget was reached. Empty
        points when some parameter has no ordinary value.

    Notes:
        A parameter over the integers has an integer for its ordinary
        value: the first of 0, 1, -1 its bound admits.
    """
    import itertools
    from .domain import (ABSENT, _as_domain, _Sentinel, admitted,
                         domain_contains, realise_sentinel)

    def inside(value, bound) -> bool:
        try:
            return bound is None or bool(domain_contains(value, bound))
        except Exception:
            return False

    def over_integers(bound) -> bool:
        try:
            return bound is not None and \
                _as_domain(bound).base_type in ("Z", "N")
        except Exception:
            return False

    def key(point: dict) -> tuple:
        def one(v):
            if type(v) in (int, float) and v == v:
                try:
                    return ("number", float(v))
                except OverflowError:
                    return ("number", repr(v))
            return (type(v).__name__, repr(v))
        return tuple((k, one(point[k])) for k in sorted(point))

    base = {p: _an_ordinary_value((cj_domain or {}).get(p))
            for p in facts.params}
    for p, value in base.items():
        bound = (cj_domain or {}).get(p)
        if value is _NO_VALUE and over_integers(bound):
            base[p] = next((k for k in (0, 1, -1) if inside(k, bound)),
                           _NO_VALUE)
    if any(v is _NO_VALUE for v in base.values()):
        return [], None
    points: list = []
    seen: dict = {}
    members = [0, 0]

    def add(point: dict, member: bool = False) -> None:
        found = key(point)
        if found not in seen:
            seen[found] = len(points)
            points.append(point)
        if member:
            members[0] += seen[found] < WITNESS_POINTS
            members[1] += 1

    for pick in (lambda lo, hi: hi, lambda lo, hi: lo,
                 lambda lo, hi: (lo + hi) / 2):
        point = dict(base)
        for p in facts.params:
            bound = (cj_domain or {}).get(p)
            if not (isinstance(bound, (list, tuple)) and len(bound) == 2
                    and all(isinstance(b, (int, float)) and math.isfinite(b)
                            for b in bound)):
                continue
            value = pick(*bound)
            try:
                if domain_contains(value, bound):
                    point[p] = value
            except Exception:
                pass
        add(point)
    add(dict(base))
    listed_of: dict = {}
    for p in facts.params:
        bound = (cj_domain or {}).get(p)
        if bound is None:
            continue
        try:
            pieces = _as_domain(bound).pieces
        except Exception:
            pieces = ()
        listed_of[p] = sorted(
            (v for piece in pieces if isinstance(piece, frozenset)
             for v in piece
             if type(v) in (int, float) and not isinstance(v, _Sentinel)
             and math.isfinite(v)), key=lambda v: (v, repr(v)))
    for source in sorted(tests):
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            for name, number in itertools.permutations(sides, 2):
                if not (isinstance(name, ast.Name) and name.id in base
                        and isinstance(number, ast.Constant)
                        and type(number.value) in (int, float)
                        and math.isfinite(number.value)):
                    continue
                at = float(number.value)
                bound = (cj_domain or {}).get(name.id)
                around = [math.nextafter(at, math.inf), at,
                          math.nextafter(at, -math.inf)]
                if over_integers(bound):
                    around += [math.floor(at) + 1, math.ceil(at),
                               math.floor(at), math.ceil(at) - 1]
                listed = listed_of.get(name.id, [])
                if listed:
                    import bisect
                    at_or_after = bisect.bisect_left(listed, at)
                    after = bisect.bisect_right(listed, at)
                    around += [listed[i] for i in (at_or_after - 1, after)
                               if 0 <= i < len(listed)]
                for value in around:
                    if inside(value, bound):
                        add({**base, name.id: value})
    for p in facts.params:
        bound = (cj_domain or {}).get(p)
        if bound is None:
            continue
        try:
            absent, holes = admitted(bound)
            missing = [v for s in ([ABSENT] if absent else []) + list(holes)
                       for v in realise_sentinel(s)]
        except Exception:
            continue
        for value in missing:
            add({**base, p: value})
    for p in facts.params:
        bound = (cj_domain or {}).get(p)
        if bound is None or not over_integers(bound):
            continue
        for value in (0, 1, -1, 2, -2):
            if inside(value, bound):
                add({**base, p: value})
    for p in facts.params:
        bound = (cj_domain or {}).get(p)
        for value in listed_of.get(p, []):
            if inside(value, bound):
                add({**base, p: value}, member=True)
    short = (None if len(points) <= WITNESS_POINTS
             else (members[0], members[1], len(points)))
    return points[:WITNESS_POINTS], short


# :draft how many points one witness search tries: a budget of calls
WITNESS_POINTS = 24


def _same_point(a: dict, b: dict) -> bool:
    """Whether two points hold the same values, nan equal to nan."""
    return a.keys() == b.keys() and all(
        a[k] is b[k] or a[k] == b[k]
        or (isinstance(a[k], float) and isinstance(b[k], float)
            and a[k] != a[k] and b[k] != b[k])
        for k in a)


def _negation_witnessed(ctx, fn, facts, disproof=None):
    """Intent:
        The proof of `not is_state_safe(f)` or `not is_deterministic(f)`
        by a witness that was run, a result that says why none could be
        looked for, or None when none was found. Each claim says a call
        exists: one after which a module-level value the examination
        names as written has changed, or two calls with the same
        arguments whose results differ. The calls are made in a child
        process (`_contained.witness`) at a few points of the claim's
        domain (`_witness_points`); the sketch names the point and what
        changed, describes each value by its type and size and never
        shows one, and says the child imported the module afresh.
        Nothing in this process is called or changed.

    Notes:
        The function is run only when its examination read everything
        and found no write other than to module-level values of its
        project, draws from the shared random generator, items of
        `os.environ`, text printed to standard output and an entry of
        `sys.modules` assigned under a key written out, of each of
        which the child has its own, so that the calls change nothing
        outside the child. A call that raises has written what it wrote
        before the raise, and returns no result to compare. A function
        that writes anything else, or that no child can import, is not
        called: `not is_state_safe(f)` is then read from the source
        where it shows a call that writes (`_write_read_as_run`), a
        function that opens a file for writing is undecided, saying
        that file writers are not run, and a function no child can
        import is undecided with the reason otherwise. An environment
        variable is named only when the source writes its name out.
    """
    from . import _contained
    from ._examine import _unwrapped, examine
    from .claim_families import _generator_parameter
    from .gates import _fmt_point
    from .symbolic._proof_support import ProofResult
    kind = getattr(ctx.family, "_base_name", None)
    if kind not in ("is_state_safe", "is_deterministic"):
        return None
    effects = examine(fn, _generator_parameter(fn, facts)
                      if kind == "is_state_safe" else None)
    # an item of os.environ written is written in the child's own copy
    in_environ = [site for site in effects.writes
                  if " changes os.environ (" in site.text]
    drawn = [site for site in effects.writes
             if "the shared random generator" in site.text]
    printed = [site for site in effects.writes
               if site.text.endswith(" calls print(), which writes to "
                                     "standard output")]
    entered = {site: ast.literal_eval(found.group(1))
               for site in effects.writes
               if (found := re.search(
                   r" changes sys\.modules \(sys\.modules\[('[^'\\]*'"
                   r"|\"[^\"\\]*\")\] = \.\.\.\)$", site.text))}
    runnable = not (effects.unknowns or effects.unknown_writes) and all(
        "module-level" in site.text
        or site in drawn or site in in_environ or site in printed
        or site in entered
        for site in effects.writes)
    cj_domain = ctx.cj_domain or {}
    names = list(facts.params)
    meta = dict(getattr(disproof, "meta", None) or {})
    why_not = _contained.not_importable(fn)
    if why_not is not None or not runnable:
        shown = (disproof.counterexample or disproof.sketch or ""
                 if disproof is not None else "")
        read = (_write_read_as_run(fn, facts, effects, cj_domain)
                if kind == "is_state_safe" else None)
        if read is not None:
            what, conditions, point = read
            if conditions:
                under = " and ".join(
                    f"`{source}`" if taken else f"`not ({source})`"
                    for source, taken in conditions)
                where = (f"under {under}, which holds at "
                         f"{_fmt_point(point, names)} in the claim's domain")
            else:
                where = "which every call executes"
            return ProofResult(
                "proven",
                sketch=("the positive claim is falsified, and that "
                        "evidence proves the negation: " + shown
                        + f"; read from the source and not run: f {what} "  # :draft
                        f"as the first statement of its body, {where}"),
                meta=meta)
        if kind == "is_state_safe" and any(
                site.text.endswith(" opens a file for writing")
                for site in effects.writes):
            return ProofResult(
                "undecided",
                sketch=("a file is opened for writing; whether it is "  # :draft
                        "changed is not decided without running, and "
                        "file writers are not run: " + shown),
                meta=meta)
        if why_not is None:
            return None
        return ProofResult(
            "undecided",
            sketch=(f"f cannot be run contained ({why_not}, so no child "  # :draft
                    "process can import it), no call was run to witness "
                    "the negation, and the positive claim is falsified "
                    "only from the source: " + shown),
            meta=meta)
    points, short = _witness_search(facts, cj_domain, effects.own_tests)
    if not points:
        return None
    watched = set(effects.module_writes)
    own = _unwrapped(fn)
    rebinds = f"{getattr(own, '__name__', '')} rebinds the module-level "
    for site in effects.writes:
        # `global n; n += 1` in f itself: the name is in f's own module
        if site.text.startswith(rebinds) and getattr(own, "__module__", None):
            watched.add((own.__module__, site.text[len(rebinds):]))
    seen = _contained.witness(
        fn, kind, [[point[p] for p in names] for point in points],
        sorted(watched), _declared_elements(cj_domain),
        environ=bool(in_environ), generators=bool(drawn),
        stdout=bool(printed),
        entries=({"sys.modules": sorted(set(entered.values()))}
                 if entered else None))
    if "failed" in seen or (not seen.get("seen") and seen.get("unread")):
        return ProofResult(
            "undecided",
            sketch=("no witness of the negation was seen: "  # :draft
                    + _shown(seen.get("failed") or seen.get("unread"), 240)),
            meta=meta)
    if not seen.get("seen") and short is not None:
        tried, listed, ordered = short
        searched = (f"{tried} of the {listed} members of the claim's set "
                    f"were tried" if listed
                    else f"{WITNESS_POINTS} of {ordered} points were tried")
        return ProofResult(
            "undecided",
            sketch=(f"no witness of the negation was seen: the budget of "  # :draft
                    f"{WITNESS_POINTS} points was reached before the "
                    f"search was done, and {searched}"),
            meta=meta)
    ran = seen.get("ran")
    if not seen.get("seen") and isinstance(ran, int) and ran > 0:
        calls = f"{ran} point{'' if ran == 1 else 's'} of the claim's domain"
        happened = ("the call was run at " + calls + ", and nothing "  # :draft
                    "it holds changed"
                    if kind == "is_state_safe" else
                    "the call was run twice at " + calls + ", and the "  # :draft
                    "two results did not differ")
        return ProofResult(
            "undecided",
            sketch=("the positive claim is falsified only from the source, "  # :draft
                    "and " + happened + ", so its negation is not proven: "
                    + (disproof.counterexample or disproof.sketch or ""
                       if disproof is not None else "")),
            meta=meta)
    try:
        point = points[seen["point"]] if seen.get("seen") else None
    except (IndexError, TypeError):
        point = None
    if point is None:
        return None
    where = _fmt_point(point, names) or "the call with no arguments"
    ran = (f"the call at {where} was run in a child process that "  # :draft
           f"imported f's module afresh, and ")
    what = seen.get("seen")
    if kind == "is_state_safe" and what == "write" \
            and seen.get("name") in {name for _module, name in watched}:
        said = ran + (f"the module-level {_shown(seen.get('name'))} "  # :draft
                      f"changed ({_shown(seen.get('before'))} before it, "
                      f"{_shown(seen.get('after'))} after it)")
    elif kind == "is_state_safe" and what == "environ":
        def length(n) -> str:
            return ("not set" if not isinstance(n, int)
                    else f"{n} character{'' if n == 1 else 's'} long")
        name = str(seen.get("name"))
        written_out = any(repr(name) in site.text or f'"{name}"' in site.text
                          for site in in_environ)
        variable = (f"the environment variable {_shown(name)}"
                    if written_out else
                    "an environment variable whose name the source does "  # :draft
                    "not write out")
        said = ran + (f"{variable} was "  # :draft
                      f"{length(seen.get('before'))} before it and "
                      f"{length(seen.get('after'))} after it")
    elif kind == "is_state_safe" and what == "generator" \
            and seen.get("name") in ("random", "numpy.random"):
        said = ran + (f"the state of the shared random generator "  # :draft
                      f"({_shown(seen.get('name'))}) changed")
    elif kind == "is_state_safe" and what == "stdout" \
            and isinstance(seen.get("count"), int):
        count = seen["count"]
        said = ran + (f"{count} character{'' if count == 1 else 's'} "  # :draft
                      f"{'was' if count == 1 else 'were'} written to "
                      f"standard output")
    elif kind == "is_state_safe" and what == "entry" \
            and seen.get("key") in entered.values():
        said = ran + (f"sys.modules[{str(seen.get('key'))!r}] changed "  # :draft
                      f"({_shown(seen.get('before'))} before it, "
                      f"{_shown(seen.get('after'))} after it)")
    elif kind == "is_deterministic" and what == "results":
        said = (f"two calls at {where} were run in a child process that "  # :draft
                f"imported f's module afresh, and returned two results "
                f"that differ ({_shown(seen.get('first'))}, then "
                f"{_shown(seen.get('second'))})")
    else:
        return None
    return ProofResult(
        "proven",
        sketch=f"proven by a witness: {said}",  # :draft
        meta={"mathema.corroboration": "reproduced",
              "mathema.witness_executed": True})


def _shown(text, limit: "int | None" = None) -> str:
    """Words a child process sent back (a name, or a value described
    by its type and size), as one line no longer than `limit`."""
    from ._contained import SHOWN
    limit = limit or SHOWN
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _write_read_as_run(fn, facts, effects, cj_domain) -> "tuple | None":
    """Intent:
        `(what, conditions, point)` when the source of `fn` shows a call
        that writes outside it, else None. `what` says the write, a
        recognised one (`_recognised_write`) that is the first statement
        of the body, or the first statement of the branch of an `if`
        that is itself first, at any depth. `conditions` are the tests
        on the way to it, as (source, True for the body or False for the
        else), and `point` is a point of the claim's domain
        (`_witness_points`) at which every one of them is taken, None
        when there are no conditions: the write runs on every call.

    Notes:
        Before the write only a docstring, `global`, `pass` and the
        import of a standard-library module already loaded may stand:
        none can raise or return. A test is read only in the form the
        unreachable-code rule reads (`_literal_test_region`: one
        parameter nothing binds again against numeric literals, joined
        by `and`, `or`, `not`), in the function's own body; it is
        evaluated at the point as Python evaluates it, a float or an
        integer against a literal.
    """
    from ._examine import _project_source
    from .claim_families import _literal_test_region
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__") \
            or inspect.isgeneratorfunction(fn) \
            or inspect.iscoroutinefunction(fn) \
            or inspect.isasyncgenfunction(fn):
        return None
    try:
        tree = _project_source(fn)
    except Exception:
        return None
    if not isinstance(tree, ast.FunctionDef) or tree.decorator_list:
        return None
    modules: dict = {}
    declared_global: set = set()

    def first_of(body, top: bool = False):
        body = list(body)
        if top and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        for stmt in body:
            if isinstance(stmt, ast.Global):
                declared_global.update(stmt.names)
            # :draft the import of a loaded standard-library module is
            # read as unable to raise
            elif isinstance(stmt, ast.Import) and all(
                    "." not in a.name and a.name in sys.stdlib_module_names
                    and a.name in sys.modules for a in stmt.names):
                for a in stmt.names:
                    modules[a.asname or a.name] = sys.modules[a.name]
            elif not isinstance(stmt, ast.Pass):
                return stmt
        return None

    def found(body, conditions, top=False):
        first = first_of(body, top)
        if first is None:
            return None
        what = _recognised_write(first, fn, tree, modules, declared_global)
        if what is not None:
            return what, conditions
        if not isinstance(first, ast.If):
            return None
        source = ast.unparse(first.test)
        read = _literal_test_region(source)
        if read is None or read[0] not in effects.fixed_params \
                or source not in effects.own_tests \
                or source in effects.nested_tests:
            return None
        return (found(first.body, [*conditions, (source, True, read[0])])
                or found(first.orelse, [*conditions, (source, False, read[0])]))

    got = found(tree.body, [], top=True)
    if got is None:
        return None
    what, conditions = got
    if not conditions:
        return what, [], None
    for point in _witness_points(facts, cj_domain, effects.own_tests):
        try:
            if all(type(point[name]) in (int, float)
                   and bool(eval(compile(source, "<test>", "eval"),
                                 {"__builtins__": {}},
                                 {name: point[name]})) == taken
                   for source, taken, name in conditions):
                return what, [(s, t) for s, t, _n in conditions], point
        except Exception:
            continue
    return None


def _recognised_write(stmt, fn, tree, modules: dict,
                      declared_global: set) -> "str | None":
    """Intent:
        What a statement writes outside the call, when it is one of the
        writes read from the source: `NAME.append(arg)` on a
        module-level list; `NAME += k` under `global NAME` for a
        module-level integer and a non-zero integer literal `k`; and
        `del os.environ["K"]` for a key set when it is read. Each
        changes what it writes on every call that reaches it. None for
        any other statement: `os.environ["K"] = "V"` changes nothing
        when the variable already holds V, and `open(path, mode)`
        changes a file only where the path can be written, neither of
        which the source shows.

    Notes:
        `arg` is a parameter or a literal. A name is module-level when
        nothing in the function binds it; `modules` holds the modules
        the body's leading imports bind. Each value's type is the one
        held when it is read.
    """
    import builtins
    params = {a.arg for a in (*tree.args.posonlyargs, *tree.args.args,
                              *tree.args.kwonlyargs)}
    every = set(params)
    for extra in (tree.args.vararg, tree.args.kwarg):
        if extra is not None:
            every.add(extra.arg)
    stored = {node.id for node in ast.walk(tree)
              if isinstance(node, ast.Name)
              and isinstance(node.ctx, (ast.Store, ast.Del))}
    bound = {node.name for node in ast.walk(tree) if node is not tree
             and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef))}
    imported = {(alias.asname or alias.name).split(".")[0]
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names}
    scope = getattr(fn, "__globals__", None) or {}
    free = set(getattr(fn.__code__, "co_freevars", ()))
    missing = object()

    def value_of(name: str):
        """What a name read in the body holds: a leading import's
        module, or the module-level value when nothing binds it."""
        if name in modules and name not in stored and name not in every \
                and name not in bound:
            return modules[name]
        if name in every or name in free or name in bound \
                or name in imported or name in stored:
            return missing
        if name in scope:
            return scope[name]
        return getattr(builtins, name, missing)

    def module_level(name: str) -> bool:
        return (name in scope and name not in every and name not in free
                and name not in bound and name not in imported)

    def environ_item(target) -> "str | None":
        if not (isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)):
            return None
        holder = target.value
        if isinstance(holder, ast.Attribute) and holder.attr == "environ" \
                and isinstance(holder.value, ast.Name) \
                and value_of(holder.value.id) is os:
            return target.slice.value
        if isinstance(holder, ast.Name) and value_of(holder.id) is os.environ:
            return target.slice.value
        return None

    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        target = call.func
        if not (isinstance(target, ast.Attribute) and target.attr == "append"
                and isinstance(target.value, ast.Name)
                and len(call.args) == 1 and not call.keywords):
            return None
        name, arg = target.value.id, call.args[0]
        if not module_level(name) or name in stored \
                or name in declared_global or type(scope[name]) is not list:
            return None
        if (isinstance(arg, ast.Constant)
                or isinstance(arg, ast.Name) and arg.id in params
                and arg.id not in stored):
            return f"appends to the module-level {name}"
        return None
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add) \
            and isinstance(stmt.target, ast.Name):
        name, step = stmt.target.id, stmt.value
        if (name in declared_global and module_level(name)
                and type(scope[name]) is int
                and isinstance(step, ast.Constant)
                and type(step.value) is int and step.value != 0):
            return f"adds to the module-level {name}"
        return None
    if isinstance(stmt, ast.Delete) and len(stmt.targets) == 1:
        key = environ_item(stmt.targets[0])
        if key is not None and key in os.environ:
            return f"deletes os.environ[{key!r}]"
        return None
    return None


def _provenance_meta(proof) -> dict:
    """Intent:
        The proof-mechanism provenance worth carrying onto the output
        record: the deciding mechanism and, when two engines disagreed
        about the same integral, the structured account of who said
        what and who refereed; what a likeness guard admits
        (`mathema.likeness`); and what a domain guard excludes and lets
        through (`mathema.excluded`).

    Notes:
        The keys are optional record decoration, internal to mathema
        and its siblings; the spec-level evidence statement is the
        `route` field; nothing external should rely on these.
    """
    meta = {}
    for key in ("mathema.derive_route", "mathema.engine_disagreement",
                "mathema.missing", "mathema.path_no_value",
                "mathema.matrix_lemmas", "mathema.smt", "mathema.assumptions",
                "mathema.rests_on_membership",
                "mathema.corroboration", "mathema.corroboration_unexecutable",
                "mathema.corroboration_reason", "mathema.definitions",
                "mathema.exact_witness", "mathema.witness_exact_run",
                "mathema.sweep_inexact",
                "mathema.sweep_precision", "mathema.sweep_beyond_precision",
                "mathema.reproduced_in", "mathema.not_reproduced",
                "mathema.likeness", "mathema.excluded"):
        if key in proof.meta:
            meta[key] = proof.meta[key]
    return meta


# the soundness gates live in mathema/gates.py, beside the
# corroboration engine they drive
from .gates import (  # noqa: E402
    FLOAT_FAMILY as FLOAT_FAMILY,
    MATH_ONLY_ROUTE as MATH_ONLY_ROUTE,
    companion_name as companion_name,
    _EXTREME as _EXTREME,
    _corroboration_gate as _corroboration_gate,
    _float_companion as _float_companion,
    _fmt_point as _fmt_point,
    _point_evaluator as _point_evaluator,
    passed_not_called as passed_not_called,
)

def _stmt_lines(nodes) -> set:
    """Every statement's line number under the given AST nodes."""
    return {stmt.lineno for node in nodes for stmt in ast.walk(node)
            if isinstance(stmt, ast.stmt)}


def _derive_line_coverage(fn, facts, domain):
    """The body statement lines a derive proof over `domain` actually
    covers: the whole body MINUS the branches `domain` proves
    unreachable (a domain-restricted proof never reasons about a branch
    its domain excludes). Returns `None` (read by the caller as 'the
    whole body') when there are no branches, no domain restriction, or
    the branch analysis cannot resolve every pruned branch to lines, so
    the derive coverage stays all-or-nothing there rather than
    under-counting on a partial analysis, and for a callable standing
    for a function another frontend read, whose lines are not in a
    Python file (`analysis.foreign_body`). This is provenance for the
    implementation-coverage pass, never a verdict."""
    tree = getattr(facts, "tree", None)
    if tree is None or not domain:
        return None
    ifs = [n for n in ast.walk(tree) if isinstance(n, ast.If)]
    if not ifs:
        return None
    try:
        from .symbolic import _bind_params, _unmodified_params
        from .symbolic._conditioned import (_affine_locals,
                                            _branch_condition_truth)
        unmodified = _unmodified_params(tree, set(facts.params))
        params, _aggregate = _bind_params(fn, facts)
        affine = _affine_locals(tree, unmodified, params)
        dead: set = set()
        for node in ifs:
            truth = _branch_condition_truth(node.test, domain, unmodified,
                                            affine, params)
            if truth is True:                 # the else is unreachable
                dead |= _stmt_lines(node.orelse)
            elif truth is False:              # the if-body is unreachable
                dead |= _stmt_lines(node.body)
    except Exception:
        return None
    if not dead:
        return None                           # nothing pruned: whole body
    live = _stmt_lines([tree]) - dead
    # facts.tree's line numbers are 1-based within the function's own
    # source block; map them to absolute FILE lines so the coverage pass
    # (which works in file lines) can intersect them.
    from .analysis import foreign_body
    if foreign_body(fn):
        return None
    try:
        first_line = inspect.getsourcelines(fn)[1]
    except (OSError, TypeError):
        return None
    return {first_line - 1 + ln for ln in live}


def _adjudicate_examined(ctx: "_ClaimContext", fn, facts) -> "Probe":
    """Intent:
        The row for a family decided by examination alone: proven,
        falsified with the examined site as the witness, or unknown with
        what could not be read, on the examine route. A disproof from a
        package's examination is unknown and uncorroborated, its reason
        `corroboration.WITNESS_NOT_RUN`, and so is its negation unless
        mathema's own witness call proves it (`_negation_witnessed`):
        only mathema's own examinations disprove with a site in the
        source.
    """
    cj, statement, note = ctx.cj, ctx.statement, ctx.note
    derive = families._routes_of(ctx.family)["derive"]
    try:
        from ._tolerance import bare as _bare_tolerance
        proof = families._call_derive(derive, fn, facts, cj.lhs, cj.rhs,
                                    cj.relation, domain=ctx.cj_domain,
                                    tolerance=_bare_tolerance(
                                        cj.tolerance, "an examined family"))
    except TimeoutError:
        raise
    except Exception as exc:
        return Probe(cj.name, statement, "unknown", route="examine",
                     note=f"{note}; the examination failed: "
                          f"{type(exc).__name__}: {exc}".lstrip("; "))
    from .corroboration import WITNESS_NOT_RUN
    unrun = proof is not None and (
        proof.status == "disproven" and not families._is_core(derive)
        or proof.status == "undecided"
        and (proof.meta or {}).get("mathema.corroboration_reason") == WITNESS_NOT_RUN)
    if unrun and cj.negated:
        # the package's word decides nothing, and mathema's own witness
        # call, run in a child process, may still prove the negation
        witnessed = _negation_witnessed(ctx, fn, facts)
        if witnessed is not None and witnessed.status == "proven":
            return Probe(cj.name, statement, "proven", route="examine",
                         sketch=witnessed.sketch, note=note,
                         meta=dict(witnessed.meta or {}) or None)
    if proof is not None and proof.status == "disproven" \
            and not families._is_core(derive):
        # a package's examination is held to the rule every family is:
        # its witness is not a run, so it decides neither the claim nor
        # its negation
        return Probe(cj.name, statement, "unknown", route="examine",
                     sketch=proof.sketch,
                     note=(f"{note}; the family's counterexample "  # :draft
                           f"({proof.counterexample}) was not run, and a "
                           f"falsification needs a run of the code that "
                           f"shows it").lstrip("; "),
                     meta=unrun_witness_meta(proof.meta))
    if proof is not None and cj.negated:
        if proof.status == "proven":
            proof = replace_proof(proof, "disproven",
                                  "the positive claim is proven, so its "
                                  "negation is falsified: " + (proof.sketch or ""))
        elif proof.status == "disproven" \
                and not _executed_disproof(proof, families._is_core(derive)):
            proof = (_negation_witnessed(ctx, fn, facts, proof)
                     or _unexecuted_negation(proof, cj))
        elif proof.status == "disproven":
            proof = replace_proof(proof, "proven",
                                  "the positive claim is falsified, and that "
                                  "evidence proves the negation: "
                                  + (proof.counterexample or proof.sketch or ""))
    meta = dict(getattr(proof, "meta", None) or {}) or None
    if proof is None or proof.status not in ("proven", "disproven"):
        why = (proof.sketch if proof is not None and proof.sketch
               else "the examination could not decide it")
        return Probe(cj.name, statement, "unknown", route="examine",
                     sketch=getattr(proof, "sketch", None),
                     note=f"{note}; {why}".lstrip("; "), meta=meta)
    if proof.status == "proven":
        return Probe(cj.name, statement, "proven", route="examine",
                     sketch=proof.sketch, note=note, meta=meta)
    return Probe(cj.name, statement, "falsified", route="examine",
                 sketch=proof.sketch, counterexample=proof.counterexample,
                 note=note, meta=meta)


def _numeric_pieces(pieces) -> list:
    """Intent:
        A bound's pieces over the numbers alone: each finite set without
        its sentinels (`∅`, `None`), and a set of sentinels only left
        out. A value claim's mathematics is over the numbers; the
        sentinels are its missing and absence companions' business.
    """
    from .domain import is_sentinel
    out = []
    for piece in pieces:
        if isinstance(piece, frozenset):
            numbers = frozenset(v for v in piece if not is_sentinel(v)
                                and v is not None)
            if numbers:
                out.append(numbers)
            continue
        out.append(piece)
    return out


def _guard_interval(bound) -> "tuple | None":
    """Intent:
        `(lo, hi, closed_lo, closed_hi)` for a guard bound that is one
        real interval (a pair or a real `Domain` of one such piece),
        else None.
    """
    pieces = getattr(bound, "pieces", None)
    if pieces is not None:
        pieces = _numeric_pieces(pieces)
        if getattr(bound, "base_type", "R") != "R" or len(pieces) != 1 \
                or getattr(bound, "dims", ()):
            return None
        bound = pieces[0]
    if isinstance(bound, (tuple, list)) and not isinstance(bound, frozenset) \
            and len(bound) == 2:
        try:
            lo, hi = float(bound[0]), float(bound[1])
        except (TypeError, ValueError):
            return None
        return (lo, hi, getattr(bound, "closed_lo", True),
                getattr(bound, "closed_hi", True))
    return None


def _real_set(bound):
    """Intent:
        A real domain bound (an interval, a union of intervals, a
        finite set of numbers, the reals or the integers) as the sympy
        set of the numbers it holds, open ends kept open; a hole or an
        absence it admits is no number and is left out. None for
        anything else.
    """
    from .domain import is_sentinel
    import sympy
    if bound is None:
        return None
    single = _guard_interval(bound)
    if single is not None:
        lo, hi, closed_lo, closed_hi = single
        from .domain import exact_number
        return sympy.Interval(exact_number(lo), exact_number(hi),
                              not closed_lo, not closed_hi)
    pieces = getattr(bound, "pieces", None)
    if pieces is not None:
        pieces = _numeric_pieces(pieces)
    base = getattr(bound, "base_type", None)
    if base not in ("R", "Z", "N") or getattr(bound, "dims", ()):
        return None
    if not pieces:
        return {"R": sympy.S.Reals, "Z": sympy.S.Integers,
                "N": sympy.S.Naturals0}[base]
    parts = []
    for piece in pieces:
        if isinstance(piece, frozenset):
            from .domain import exact_number
            try:
                parts.append(sympy.FiniteSet(*[exact_number(v)
                                               for v in piece
                                               if not is_sentinel(v)]))
            except Exception:
                return None
            continue
        found = _real_set(piece)
        if found is None:
            return None
        parts.append(found)
    joined = sympy.Union(*parts)
    if base == "Z":
        joined = joined & sympy.S.Integers
    if base == "N":
        joined = joined & sympy.S.Naturals0
    return joined


def _finite_members(bound) -> "frozenset | None":
    """Intent:
        The members of a finite domain bound (a set of values, or an
        enumerated domain with no shape), holes and absence left out.
        None for any other bound, or one with no member left.
    """
    from .domain import Domain, _is_enumerated, is_sentinel
    if isinstance(bound, frozenset):
        members = frozenset(v for v in bound if not is_sentinel(v))
    elif isinstance(bound, Domain) and _is_enumerated(bound) and not bound.dims:
        members = frozenset(v for piece in bound.pieces for v in piece
                            if not is_sentinel(v))
    else:
        return None
    return members or None


def _guard_refuses_part_of_the_claim(ctx: "_ClaimContext", fn, facts
                                     ) -> "str | None":
    """Intent:
        Why the derive route leaves a claim to the executed guard, or
        None: the function is wrapped by `enforce_domain()`, and some
        call of f in the claim passes a parameter an argument that is
        not shown, exactly, to stay inside the interval the guard
        admits over the claim's own region.

    Notes:
        The argument's range is computed with sympy (`imageset` of the
        argument over the claim's interval for its one variable), under
        the wall-clock cap; anything it cannot show inside counts as
        refused, since a proof must not reach inputs the function
        refuses.
    """
    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    if not enforced:
        return None
    names = {"f", getattr(fn, "__name__", "f")}
    cj = ctx.cj
    sides = [cj.lhs, cj.rhs, *[rhs for _l, _r, rhs in (cj.links or [])]]
    for side in sides:
        try:
            tree = ast.parse(side or "", mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in names):
                continue
            for p, arg in zip(facts.params, node.args):
                if p not in enforced or \
                        facts.param_kinds.get(p) in SEQUENCE_KINDS:
                    continue
                text = ast.unparse(arg)

                def inside(text=text, bound=enforced.get(p)):
                    listed = _finite_members(ctx.cj_domain.get(text))
                    if listed is not None:
                        # a parameter passed as itself over a finite set
                        # stays inside when the guard admits every member
                        from .domain import domain_contains
                        return all(domain_contains(v, bound) for v in listed)
                    allowed = _real_set(bound)
                    if allowed is None:
                        return False
                    variables = sorted(
                        {n.id for n in ast.walk(ast.parse(text, mode="eval"))
                         if isinstance(n, ast.Name)})
                    if len(variables) != 1:
                        return False
                    (name,) = variables
                    where = _real_set(ctx.cj_domain.get(name))
                    if where is None:
                        return False
                    sym = sympy.Symbol(name, real=True)
                    expr = sympy.sympify(text, locals={name: sym})
                    if expr == sym:
                        return where.is_subset(allowed) is True
                    reached = sympy.imageset(sympy.Lambda(sym, expr), where)
                    return reached.is_subset(allowed) is True

                try:
                    ok = _with_timeout(inside, FAST_TIMEOUT_SECONDS)
                except TimeoutError:
                    ok = False
                except Exception:
                    ok = False
                if not ok:
                    return (f"the claim calls f at {text}, which is not shown "
                            f"to stay inside the domain its guard admits for "
                            f"{p}, so the derive route does not prove it; the "
                            f"executed guard decides")
    return None


def _empty_premise_parameter(ctx: "_ClaimContext", facts) -> str | None:
    """Intent:
        The parameter whose declared range the claim's premises leave
        with no point at all, or None when the premises (if any) leave
        every range non-empty or cannot be read as bounds.
    """
    if not ctx.assumption:
        return None
    from .symbolic._prove import premise_empties_domain
    try:
        premises = [(a.lhs, a.relation, a.rhs) for a in ctx.assumption]
    except AttributeError:
        return None
    return premise_empties_domain(ctx.cj_domain, set(facts.params), premises)


def _fixed_size_conflict(fn, facts, cj_domain) -> "str | None":
    """Intent:
        The reason text when the claim's bindings fix one shared
        dimension to two sizes (`dimensions.FixedSizeConflict`), else
        None. Any other dimension conflict, or a signature with no
        markers, is left to the routes.
    """
    from . import dimensions as _dims
    from .types import shapes_from_signature
    try:
        _dims.resolve(facts, shapes_from_signature(fn), claim_domain=cj_domain)
    except _dims.FixedSizeConflict as conflict:
        return str(conflict)
    except _dims.DimensionConflict:
        return None
    return None


def _fixed_dim_clash(ctx: "_ClaimContext") -> "tuple | None":
    """Intent:
        `(param, premise_text, axis_words)` for the first premise that
        bounds a dimension the claim's own binding fixes to a size the
        premise refuses (`assuming len(xs) == 5` over `[0, 1]^30`), or
        None when no premise contradicts a fixed dimension.
    """
    if not ctx.assumption:
        return None
    try:
        premises = [(a.lhs, a.relation, a.rhs) for a in ctx.assumption]
    except AttributeError:
        return None
    return _shapes.premise_against_fixed_dim(premises, ctx.cj_domain)


def _family_owns_claim(family) -> bool:
    """Intent:
        Whether `family` adjudicates the claim under its own name (a
        safety or self-agreement predicate, a derivative-sign fact, a
        matrix or output predicate), rather than dispatching on the
        function's shape and deciding whatever relation the claim
        states (the dot-product, sum and fold lifters).
    """
    if family is None:
        return False
    from .claim_families import (MatrixPropertyFamily, OutputPredicateFamily,
                                 _NamedClaimFamily)
    return isinstance(family, (_NamedClaimFamily, MatrixPropertyFamily,
                               OutputPredicateFamily))


def _language_strategy_proof(cj, fn, bound_funcs, cj_domain, extensive):
    """Intent:
        The derive verdict a language's own strategy gives a claim whose
        one quantified parameter ranges over that language, or None when
        there is no strategy, the claim quantifies more than that
        parameter, or the strategy answers with nothing usable. A proof
        carries `mathema.derive_strategy` (the language's name) in its
        meta; an undecided or unliftable answer keeps its sketch; a
        disproof becomes undecided, since only an executed witness
        falsifies.

    Notes:
        The strategy runs under the wall-clock cap, and one that raises
        is treated as having no answer.
    """
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS, FAST_TIMEOUT_SECONDS, _with_timeout
    from .domain import LanguageRef
    from .languages import derive_strategy, resolve_language
    from .symbolic._proof_support import ProofResult
    if len(cj_domain) != 1:
        return None
    ((param, bound),) = cj_domain.items()
    pieces = getattr(bound, "pieces", ())
    if len(pieces) != 1 or not isinstance(pieces[0], LanguageRef):
        return None
    try:
        language = resolve_language(pieces[0])
    except Exception:
        return None
    found = derive_strategy(language)
    if found is None:
        return None
    hook, refinements = found
    functions = {**{name: v for name, v in bound_funcs.items() if callable(v)},
                 getattr(fn, "__name__", "f"): fn, "f": fn}
    cap = EXTENSIVE_TIMEOUT_SECONDS if extensive else FAST_TIMEOUT_SECONDS
    try:
        result = _with_timeout(
            lambda: hook(param=param, lhs=cj.lhs, relation=cj.relation, rhs=cj.rhs,
                         functions=functions, refinements=refinements),
            cap)
    except TimeoutError:
        return None
    except Exception:
        return None
    if not isinstance(result, ProofResult):
        return None
    meta = {**(result.meta or {}), "mathema.derive_strategy": language.name}
    if result.status == "proven":
        return ProofResult("proven", sketch=result.sketch, quantifier=result.quantifier,
                           meta=meta)
    if result.status == "disproven":
        executed = _strategy_witness_fails(cj, fn, cj_domain, bound_funcs, param,
                                           result.witness)
        if executed is not None:
            return ProofResult(
                "disproven", sketch=result.sketch, witness=dict(result.witness),
                counterexample=result.counterexample or executed,
                meta={**meta, "mathema.witness_executed": True})
        return ProofResult("undecided",
                           sketch=f"the language's strategy claimed a disproof it did not "
                                  f"execute ({result.sketch}), so the probe decides")
    if result.status in ("undecided", "unliftable"):
        return ProofResult(result.status, sketch=result.sketch)
    return None


def _strategy_witness_fails(cj, fn, cj_domain, bound_funcs, param,
                            witness) -> "str | None":
    """Intent:
        The executed counterexample behind a language strategy's
        disproof: the witness it names for `param`, when that value is
        a member of the claim's domain and the claim, run on the real
        function there, fails. Returns the witness as text
        (`s = 'a\\n'`), or None when the strategy named no witness, the
        value is outside the domain, or the claim holds or cannot be
        evaluated there.
    """
    from .domain import domain_contains
    from .gates import _point_evaluator
    if not isinstance(witness, dict) or set(witness) != {param}:
        return None
    try:
        if not domain_contains(witness[param], cj_domain[param]):
            return None
        from . import analyze as _analyze
        deps = _point_evaluator(cj, fn, _analyze(fn), cj_domain, bound_funcs)
        if deps is None or deps["evaluate"](dict(witness)) is not False:
            return None
    except Exception:
        return None
    return f"{param} = {witness[param]!r}"


def _concatenation(expr, param: str) -> "tuple | None":
    """`(prefix, suffix)` when the parsed expression is the bare name
    `param` with string literals added before and after it (`"a" + s +
    "\\n"`), else None."""
    import ast
    if isinstance(expr, ast.Name) and expr.id == param:
        return "", ""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left, right = expr.left, expr.right
        if isinstance(right, ast.Constant) and isinstance(right.value, str):
            inner = _concatenation(left, param)
            return None if inner is None else (inner[0], inner[1] + right.value)
        if isinstance(left, ast.Constant) and isinstance(left.value, str):
            inner = _concatenation(right, param)
            return None if inner is None else (left.value + inner[0], inner[1])
    return None


def _validator_question(cj, fn, validator, param: str) -> "tuple | str":
    """Intent:
        What a claim asks of a function read as a pattern validator, as
        `(prefix, suffix, accepted)`: the claim holds exactly when
        every text `prefix + s + suffix`, `s` in the domain, is one the
        pattern accepts (`accepted` True) or one it does not (False).
        A string when the claim asks something else, saying what.

    Notes:
        Read: `raises(f(<text>), E)` for a refusing validator raising
        `E` or a subclass of it; `f(s) == s` for a refusing validator,
        which returns its argument where it does not raise; and `f(s)
        == True` or `== False` for a predicate.
    """
    import ast
    import builtins
    # `f` is the function under check; a claim binding any function is
    # turned away before this is read
    names = {"f"}
    try:
        call = ast.parse(cj.lhs.strip(), mode="eval").body
    except SyntaxError:
        return "the claim's left side is not a call of the function"
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id in names and len(call.args) == 1 and not call.keywords):
        return "the claim's left side is not one call of the function"
    around = _concatenation(call.args[0], param)
    if around is None:
        return (f"the function is called on {ast.unparse(call.args[0])}, which is more "
                f"than {param} with text added before or after it")
    if cj.relation == "raises":
        claimed = getattr(builtins, (cj.rhs or "").strip(), None)
        if validator.raises is None:
            return "the function returns the truth of the match and raises nothing"
        if not (isinstance(claimed, type) and issubclass(validator.raises, claimed)):
            return (f"the function raises {validator.raises.__name__}, which is not "
                    f"{cj.rhs.strip() or 'the exception claimed'}")
        return (*around, False)
    if cj.relation != "==":
        return f"the relation {cj.relation} is not one a pattern validator decides"
    right = cj.rhs.strip()
    if validator.raises is not None:
        if around == ("", "") and right == param:
            return ("", "", True)
        return "the claim compares the validator's value with something other than its argument"
    if right in ("True", "False") and not cj.tolerance:
        return (*around, (right == "True") != validator.negated)
    return "the claim compares the predicate's value with something other than True or False"


def _validator_breaks(cj, fn, text: str) -> bool:
    """Whether the real function, called on `text`, breaks a claim a
    validator decides: for `raises(f(...), E)` it raises no `E`; for
    `f(...) == value` it raises, or returns something other than the
    value claimed (the text itself, `True` or `False`)."""
    import builtins
    try:
        returned = fn(text)
    except Exception as e:
        if cj.relation == "raises":
            return not isinstance(e, getattr(builtins, cj.rhs.strip(), ()))
        return True
    if cj.relation == "raises":
        return True
    right = cj.rhs.strip()
    if right in ("True", "False"):
        return returned is not (right == "True")
    return returned != text


def _validator_statement(fn, cj_domain) -> "tuple | str | None":
    """Intent:
        `(validator, param, base, stated)` when `fn` is a pattern
        validator, `cj_domain` binds one variable over one language and
        a registered predicate word reads the function's match call:
        the validator, the claim's variable (whatever the function's
        parameter is named), its language and the language of the
        membership statement, `L[<base>, <word> (<pattern>)]`. None
        when `fn` is no validator or the claim binds more than one
        variable; a string saying why there is no statement when it is
        one.
    """
    from ._validators import read_validator
    from .domain import Domain, LanguageRef, Predicate
    from .languages import word_reading_call
    if len(cj_domain) != 1:
        return None
    ((param, bound),) = cj_domain.items()
    validator = read_validator(fn)
    if isinstance(validator, str):
        return None
    reading = word_reading_call(validator.accepts)
    if reading is None:
        return (f"definition-unread(re.Pattern.{validator.mode}): no registered "
                f"predicate word reads the call")
    word, arguments = reading
    base = bound if isinstance(bound, LanguageRef) else (
        bound.pieces[0] if isinstance(bound, Domain) and len(bound.pieces) == 1
        and not bound.excluded and isinstance(bound.pieces[0], LanguageRef) else None)
    if base is None:
        return (f"the domain of {param} is not one language, so the validator "
                f"has no membership statement over it")
    stated = LanguageRef(base.name, base.refinements, tuple(sorted(
        {*base.predicates, Predicate(word.word, arguments)})))
    return validator, param, base, stated


def _every_text_language():
    """Intent:
        The language of every text: a `StringLanguage` named `text`
        that holds every `str`, its persisted form stating the term
        over all code points (any number of characters, each any code
        point) under `TERM_KEY` and, as the same term, under the
        earlier key `definition`, which a predicate word's `refine`
        may still read from its base language.
    """
    from . import regular
    from .languages import TERM_KEY, StringLanguage
    term = {"kind": regular.KIND, "version": regular.VERSION,
            "alphabet": [[0, regular.MAX_CODE_POINT]], "exact": True,
            "language": {"op": "repeat", "arg": {"op": "chars",
                                                 "ranges": [[0, regular.MAX_CODE_POINT]]},
                         "min": 0, "max": None}}
    return StringLanguage("text", char_ok=lambda c: True,
                          schema={TERM_KEY: term, "definition": term})  # :draft


def _accepted_over_every_text(validator):
    """The language of every text the validator's match accepts, as the
    registered predicate word reading the match states it over a
    language of all text; a phrase saying why there is none when the
    word does not apply there or states no definition."""
    from . import regular
    from .languages import _term_of, word_reading_call
    reading = word_reading_call(validator.accepts)
    if reading is None:
        return "no registered predicate word reads the call"
    word, arguments = reading
    every = _every_text_language()
    try:
        if word.applies is not None and not word.applies(every):
            return f"the word {word.word} does not apply to every text"
        over = word.refine(every, arguments, False)
        if regular.is_definition(_term_of(over)):
            return over
    except Exception as e:
        return f"the word {word.word} gives no language over every text ({e})"
    return f"the word {word.word} states no definition over every text"


def _a_language_of_texts(ref) -> bool:
    """Whether the language `ref` names is a language of `str` values."""
    from .languages import resolve_language
    try:
        return getattr(resolve_language(ref), "kind", None) == "string"
    except Exception:
        return False


def _premise_is_f_defined(cj) -> bool:  # :draft
    """Whether a claim's premise is exactly `f is defined` (or its
    other spelling, `is_defined(f)`), with no region pinned to it and
    nothing joined to it."""
    text = re.sub(r"^\s*assuming\s+", "", getattr(cj, "assuming", "") or "").strip()
    return re.fullmatch(r"f\s+is\s+defined|is_defined\(\s*f\s*\)", text) is not None


def _beyond_a_plain_validator_claim(cj, bound, variable: str = "") -> "str | None":
    """Intent:
        What a claim states that the validator proof does not account
        for, or None for a plain claim: the proof reads one relation
        about calls of the function under check on texts of the
        language of the claim's one `variable`, and nothing else. A
        premise, an outcome clause, a pin, a tolerance, a chained
        comparison, a free variable other than `variable` (which `let`
        binds as `for` does), a function bound in the claim (the name
        `f` may then be another function) or a missing-value policy
        stated on the variable each make the claim more than that, and
        the claim is left to the other routes.
    """
    from .domain import Domain, _Sentinel, _sentinel_piece
    if getattr(cj, "assuming", ""):
        return "the claim has a premise"
    if getattr(cj, "outcome", ""):
        return "the claim has an outcome clause"
    if getattr(cj, "pins", None) or getattr(cj, "param_pins", None):
        return "the claim pins a value"
    if getattr(cj, "tolerance", None) is not None:
        return "the claim states a tolerance"
    if len(getattr(cj, "links", None) or []) > 1:
        return "the claim is a chain of comparisons"
    if set(getattr(cj, "free_vars", None) or ()) - {variable}:  # :draft
        return "the claim binds a free variable"
    if getattr(cj, "funcs", None):
        return "the claim binds a function, so a call in it may be another function"
    if isinstance(bound, Domain):
        stated = (bound.absent or bound.members or bound.policy is not None
                  or any(isinstance(v, _Sentinel) for v in bound.excluded)
                  or any(_sentinel_piece(p) or (isinstance(p, frozenset) and any(
                      isinstance(v, _Sentinel) or v is None for v in p))
                      for p in bound.pieces))
        if stated:
            return "the parameter's domain states a missing-value policy"
    return None


#: how many members among the definition check's strings the reading
#: check also runs
_READING_FROM_DEFINITION = 400


def _validator_reading_check(fn, validator, stated, domain, *, over=None,
                             around: tuple = ("", "")) -> dict:
    """Intent:
        Check the reading of a validator against the function itself:
        members of the parameter's languages, drawn by their samplers and
        taken from the strings their definition check compares, with the text
        `around` them the claim adds (`prefix`, `suffix`), are run
        through the real function, and each must be accepted exactly
        when it is a member of the stated language (the language
        object `over` when given, `stated` naming it in the text)
        (returned unchanged, or True,
        for an accepted text; the validator's own exception, or False,
        for a refused one). Returns the assumption the proof rests on,
        as `domain_relations.check_definition` does, with its `axiom`
        (the id taken over the definitions of the parameter's
        languages): `assumed`, with
        the corroboration record of the texts run and of those skipped
        because a language's `contains` raised on them (the artefact
        names the skipped texts), or `refuted` with the
        `disagreement`. A reading whose stated language does not
        resolve carries no corroboration.
    """
    import random

    from . import domain_relations
    from .languages import resolve_language
    text = stated if isinstance(stated, str) else repr(stated)
    seed = domain_relations._guard_seed(f"reading of {text}")
    rng = random.Random(seed)
    out = domain_relations._with_axiom(
        {"language": text,
         "statement": f"{getattr(fn, '__name__', 'f')} accepts a text exactly when it "  # :draft
                      f"is in {text}",
         "status": "assumed", "artefact": {"seed": seed, "texts run": 0}},
        *(node for _, _, most, least in domain.read for node in (most, least)))
    try:
        accepted_language = over if over is not None else resolve_language(stated)
    except Exception:
        return out
    prefix, suffix = around
    skipped: list = []

    def member(language, value) -> "bool | None":
        try:
            return bool(language.contains(value))
        except Exception:
            skipped.append(value)
            return None
    drawn: list = []
    draws = 0
    for piece, language, most, least in domain.read:
        try:
            drawn.extend(h.value for h in language.hazards())
        except Exception:
            pass
        for _ in range(domain_relations.GUARD_DRAWS):
            try:
                drawn.append(language.sample(rng))
            except Exception:
                break
            draws += 1
        # the strings the definition check compares, so a member is run
        # even where the language's own sampler draws none
        compared = domain_relations._guard_strings(
            language, most, least, domain.alphabet,
            domain_relations._guard_seed(piece))[0]
        texts = sorted({v for v in drawn if isinstance(v, str) and member(language, v)})
        taken = [v for v in compared if member(language, v)][:_READING_FROM_DEFINITION]
        texts = sorted(set(texts) | set(taken))
        for value in (prefix + t + suffix for t in texts):
            predicted = member(accepted_language, value)
            if predicted is None:
                continue
            try:
                returned = fn(value)
            except Exception as e:
                observed = False if (validator.raises is not None
                                     and type(e) is validator.raises) else None
            else:
                if validator.raises is not None:
                    observed = True if returned == value else None
                else:
                    observed = (returned is not validator.negated) \
                        if isinstance(returned, bool) else None
            if observed is not predicted:
                return {**out, "status": "refuted",
                        "disagreement": f"the function does not behave as the membership "
                                        f"statement predicts on {value!r}"}
            out["artefact"]["texts run"] += 1
    shown = list(dict.fromkeys(skipped))
    out["artefact"].update({"texts skipped": len(shown), "skipped": [
        repr(v) for v in shown[:domain_relations.GUARD_SKIPPED_SHOWN]]})
    out["corroboration"] = domain_relations.corroboration_record(  # :draft
        out["artefact"]["texts run"], len(shown), seed, draws=draws,
        **{"draws cap": domain_relations.GUARD_DRAWS,  # :draft
           "definition strings cap": _READING_FROM_DEFINITION})  # :draft
    return out


def _validator_proof(cj, fn, cj_domain):
    """Intent:
        The derive verdict for a claim over one text parameter of a
        function read as a pattern validator, or None when the function
        is not one or the claim asks something a validator does not
        decide. The claim's one variable, bound by `for` or `let` and
        named as the claim chooses, is the text the function is called
        on. The registered predicate word that reads the function's
        match call turns the validator's truth into a membership
        statement, `s in L[<the variable's language>, <word>
        (<pattern>)]`, which is resolved as a claim written in that
        text would be. The claim then asks whether the texts it calls
        the function on are all, or are none, members of that language,
        and the solver answers over the regular-language definitions.
        No separating text is a proof where the domain language and the
        statement language each have a basis checked when the claim is
        decided (`domain_relations.with_bases`, on the definitions the
        solver was given); otherwise the claim holds, its sketch naming
        the comparisons of each stated definition with its language. A
        text the solver finds is run through the real function before it
        falsifies. An undecided answer says why in its sketch.

    Notes:
        The membership statement refines the parameter's own language,
        so it speaks only of texts in that language. Where the claim
        calls the function on the parameter with text added (`f(s +
        "x")`), those texts must all lie in the parameter's language
        for the statement to cover them, which is asked first.

        Under the premise `f is defined`, read only for `f(s) == s`
        about a refusing validator, the function is called only on the
        texts it returns, those of the stated language, so a breaking
        text is one the definitions may place in that language and do
        not surely place there. A validator matching `s or ''` is read
        only over a language of texts.
    """
    from . import domain_relations, regular
    from ._validators import read_validator
    from .domain import domain_contains
    from .languages import _term_of, resolve_language
    from .symbolic._proof_support import ProofResult
    if len(cj_domain) != 1:
        return None
    ((param, bound),) = cj_domain.items()
    validator = read_validator(fn)
    if isinstance(validator, str):
        return None
    question = _validator_question(cj, fn, validator, param)
    if isinstance(question, str):
        return None
    prefix, suffix, accepted = question
    path = f"smt: membership, validator {validator.described()}"

    def undecided(why: str):
        return ProofResult("undecided", sketch=f"{path}: {why}")
    # under `f is defined`, a refusing validator is called only where it
    # returns: on the texts of the language its match accepts
    defined = _premise_is_f_defined(cj)
    if defined:
        if not (validator.raises is not None and question == ("", "", True)
                and cj.relation == "=="):
            return undecided("the premise f is defined is read only for f(s) == s about "  # :draft
                             "a function that refuses every text outside its language")
        cj = _dc_replace(cj, assuming="")
    beyond = _beyond_a_plain_validator_claim(cj, bound, param)
    if beyond is not None:
        return undecided(f"{beyond}, which this route does not account for")
    statement = _validator_statement(fn, cj_domain)
    if not isinstance(statement, tuple):
        return undecided(statement) if statement else None
    _, _, base, stated = statement
    path = f"smt: membership, {param} in {stated!r}"
    if validator.or_empty and not _a_language_of_texts(base):
        return undecided(f"the match is on {param} or '', which is {param} only for a "
                         f"text, and {base!r} is not a language of texts")  # :draft
    domain = domain_relations.defined_bound(bound)
    if domain is None:
        return undecided(f"the domain of {param} states no regular-language definition")
    # the definition decided on is the one read with the language, once
    stated_defined = domain_relations.defined_bound(stated)
    document = (stated_defined.stated.get(repr(stated)) if stated_defined is not None
                else None)
    if document is None:
        try:
            unread = _term_of(resolve_language(stated))
        except Exception as e:
            return undecided(f"{stated!r} does not resolve ({e})")
        if not regular.is_definition(unread):
            return undecided(f"definition-unread({stated!r}): the language states no "
                             f"regular-language definition")
        return undecided(f"{stated!r} states no regular-language definition read as a "
                         f"domain")
    at_most, at_least = regular.bounds(document)
    # the text the claim adds is part of every text the function is
    # called on, so its characters are in the question's alphabet
    alphabet = (domain.alphabet + regular.alphabet_of(document)
                + [[ord(c), ord(c)] for c in prefix + suffix])

    def called_on(node: dict) -> dict:
        return {"op": "concat", "args": [
            {"op": "literal", "codes": [ord(c) for c in prefix]}, node,
            {"op": "literal", "codes": [ord(c) for c in suffix]}]}
    over, stated_text = None, repr(stated)
    if prefix or suffix:
        beyond = regular.find_member(alphabet, [called_on(domain.at_least)], [domain.at_most])
        if beyond.status != "none":
            # the texts called on leave the variable's language, so the
            # statement is the language the pattern accepts over all text
            over = _accepted_over_every_text(validator)  # :draft
            if isinstance(over, str):
                return undecided(
                    f"the texts {cj.lhs.strip()} is called on are not all shown to be "
                    f"members of {base!r}, which the membership statement speaks of, and "  # :draft
                    f"{over}" + (f" ({beyond.reason})" if beyond.reason else ""))
            stated_text = f"the texts {validator.described()} accepts"  # :draft
            path = f"smt: membership, {cj.lhs.strip()} in {stated_text}"
            document = _term_of(over)
            at_most, at_least = regular.bounds(document)
            alphabet = alphabet + regular.alphabet_of(document)
            stated_defined = domain_relations._Defined(
                at_most, at_least, regular.alphabet_of(document),
                {stated_text: regular.term_hash(document)},
                ((stated_text, over, at_most, at_least),), (), {stated_text: document})
    # a text that breaks the claim is one the claim calls the function
    # on that is outside the stated language (when the claim says all
    # are accepted) or inside it (when it says none is)
    wide = (([called_on(domain.at_least)], [at_most]) if accepted
            else ([called_on(domain.at_least), at_least], []))
    narrow = (([called_on(domain.at_most)], [at_least]) if accepted
              else ([called_on(domain.at_most), at_most], []))
    if defined:
        # the function is defined exactly on the stated language, so a
        # breaking text is one of the domain the definition may hold in
        # that language and does not surely hold there
        wide = ([domain.at_least, at_least], [at_most])
        narrow = ([domain.at_most, at_most], [at_least])
    meta = {"mathema.derive_route": "smt",
            "mathema.smt": {"path": "membership, validator",
                            "statement": (f"{param} in {stated!r}" if over is None
                                          else f"{cj.lhs.strip()} in {stated_text}"),
                            "call": validator.described(),
                            "definitions": {**domain.hashes,
                                            stated_text: regular.term_hash(document)}}}
    why = ""
    for inside, outside in (wide, narrow):
        found = regular.find_member(alphabet, inside, outside)
        if found.status == "none" and (inside, outside) == wide:
            # "no such text" rests on the definitions and on the reading
            # of the function, so both are checked by drawing first
            assumptions, refuted = domain_relations.check_definitions(
                domain, *filter(None, [stated_defined]),
                literals=(prefix, suffix, prefix + suffix))
            texts, admitted = domain_relations.check_holds_only_texts(domain)
            refuted = refuted or admitted
            reading = (_validator_reading_check(fn, validator, stated, domain)
                       if over is None else
                       _validator_reading_check(fn, validator, stated_text, domain,
                                                over=over, around=(prefix, suffix)))
            refuted = refuted or reading.get("disagreement")
            # proven only where each language read has a basis checked
            # here, on the definition the solver was given
            assumptions, every, apart = domain_relations.with_bases(
                assumptions, tuple(filter(None, [domain, stated_defined])), alphabet)
            refuted = refuted or apart
            if refuted is not None:
                return undecided(f"{refuted}, so nothing is proven from it")
            said = (f"{path}, read from {validator.described()}: no text {param} "
                    f"in the domain{' where f is defined' if defined else ''} "  # :draft
                    f"makes {cj.lhs.strip()} a text "
                    f"{'outside' if accepted else 'in'} that language")
            held = "" if every else (
                f" at every value sampled, {domain_relations.sampled_words(assumptions)}")
            compared = domain_relations.compared_count(assumptions)
            assumptions.append(reading)
            verdict = "proven" if every else "holds"
            return ProofResult(
                verdict,
                meta={**meta, "mathema.assumptions": {
                    "standard": domain_relations.standard_assumptions(),
                    "definitions": assumptions, "texts": texts},
                    **({} if every else {"mathema.comparisons": compared})},  # :draft
                sketch=(f"{said}{held}; "
                        f"{domain_relations.assuming_text(assumptions, verdict)}"))
        if found.status == "unknown":
            why = why or found.reason
        if found.status != "member":
            continue
        if defined:
            # a text the function refuses is outside the premise, and on
            # one it accepts it returns its argument, so no text found
            # here breaks the claim; the definitions are too loose to say
            why = why or "the definitions do not settle where the function is defined"  # :draft
            continue
        text = found.member
        if not regular._places(text, inside, outside):
            why = why or domain_relations.UNCONFIRMED
            continue
        value = text[len(prefix):len(text) - len(suffix)]
        try:
            matched = validator.accepts(text) is not None
            in_domain = domain_contains(value, bound)
        except Exception:
            continue
        if in_domain and matched != accepted and _validator_breaks(cj, fn, text):
            return ProofResult(
                "disproven", witness={param: value},
                counterexample=f"{param} = {value!r}",
                sketch=(f"{path}, read from {validator.described()}: the solver found "
                        f"{param} = {value!r}, where the call "
                        f"{'accepts' if matched else 'refuses'} {text!r}, and the "
                        f"function run there breaks the claim"),
                meta={**meta, "mathema.witness_executed": True,
                      "mathema.rests_on_membership": sorted(meta["mathema.smt"]["definitions"])})
        why = why or domain_relations.UNCONFIRMED
    return undecided(why or domain_relations.UNCONFIRMED)


#: set while a claim runs again under a `let |inf| be B` it was offered,
#: so the offers that run makes are not run in turn
_SETTLING_OFFER: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_settling_offer", default=False)


def _with_infinity(cj, bound: float):
    """`cj` with `let |inf| be bound` as its own pseudo-infinity."""
    return _dc_replace(cj, pseudo_infinity=bound,
                       resolved_pseudo_infinity=PseudoInfinity(bound, "claim"))


def _computation_holds_with(rerun, bound: float) -> bool:
    """Intent:
        Whether a claim's computation line holds under `let |inf| be
        bound`: `rerun(bound)` runs it and returns that line's verdict,
        None when the run makes no such line. The run's calls are filed
        in a batch of their own, so the enclosing check's policy
        evidence is the check's own. False inside another such run.
    """
    from . import policy
    if _SETTLING_OFFER.get():
        return False
    settling = _SETTLING_OFFER.set(True)
    own_batch = policy._BATCH.set(policy.Batch())
    filed_under = policy._CLAIM.get()
    try:
        return rerun(bound) == "holds"
    finally:
        policy._CLAIM.set(filed_under)
        policy._BATCH.reset(own_batch)
        _SETTLING_OFFER.reset(settling)


#: the most runs of a claim under `let |inf| be B` one offer makes
_INFINITY_RERUNS = 10

#: the record key an offered `let |inf| be B` is carried under
INFINITY_OFFER = "mathema.infinity_offer"


def _power_of_ten(exponent: int) -> float:
    return float(f"1e{exponent}")


def _settle_infinity_offer(row, rerun, names, cj_domain,
                           witness: "dict | None" = None) -> None:
    """Intent:
        Offer `let |inf| be B` on a falsified line `row` where the claim
        run under that binding (`rerun(B)`, through
        `_computation_holds_with`) holds on the line. Only parameters
        among `names` that run along an unbounded direction of
        `cj_domain` are bounded by it, and B reaches every finite end
        their domain states. The B the line's conditioning gives
        (`_conditioning.infinity_candidate`) is tried first and kept
        where it holds. With `witness`, the point the line was
        falsified at, B is otherwise the largest power of ten below the
        witness's magnitude along those directions at which the run
        holds, found by bisection on the exponent; without it, only the
        conditioning's B is tried. At most `_INFINITY_RERUNS` runs are
        made, within the extensive wall-clock cap. The offer is written
        to `row.meta[INFINITY_OFFER]` as `{"bound": B, "words": "let
        |inf| be B"}`; nothing is written where no B holds.
    """
    from . import _timeout as _timeout_mod
    from .domain import unbounded_directions
    if _SETTLING_OFFER.get():
        return
    found = (getattr(row, "meta", None) or {}).get("mathema.conditioning")
    unbounded = unbounded_directions(list(names), cj_domain or {})
    floor = _conditioning.infinity_floor(unbounded, cj_domain or {})
    if not unbounded or floor is None:
        return
    lowest = max(0, math.ceil(math.log10(floor))) if floor > 0 else 0
    highest = None
    if witness is not None:
        reach = max((abs(v) for n in unbounded
                     for v in _conditioning._numbers(witness.get(n))),
                    default=0.0)
        if not math.isfinite(reach) or reach <= 0:
            return
        # the largest power of ten strictly below the witness's magnitude
        highest = math.ceil(math.log10(reach)) - 1
        if highest < lowest:
            return
    runs = [0]
    best: list = [None]

    def holds(exponent: int) -> bool:
        runs[0] += 1
        return _computation_holds_with(rerun, _power_of_ten(exponent))

    def search() -> None:
        nonlocal highest
        given = _conditioning.infinity_candidate(found)
        if given is not None:
            exponent = round(math.log10(given))
            if exponent >= lowest and (highest is None or exponent <= highest):
                if holds(exponent):
                    best[0] = exponent
                    return
                # a binding past one that fails reaches the same failure
                highest = exponent - 1 if highest is None \
                    else min(highest, exponent - 1)
        if witness is None or highest is None:
            return
        lo, hi = lowest, highest
        while lo <= hi and runs[0] < _INFINITY_RERUNS:
            mid = (lo + hi) // 2
            if holds(mid):
                best[0], lo = mid, mid + 1
            else:
                hi = mid - 1
    try:
        _timeout_mod._with_timeout(search,
                                   _timeout_mod.EXTENSIVE_TIMEOUT_SECONDS)
    except TimeoutError:
        # a B found to hold before the cap is still one that holds
        pass
    if best[0] is None:
        return
    bound = _power_of_ten(best[0])
    row.meta = {**(row.meta or {}),
                INFINITY_OFFER: {"bound": bound,
                                 "words": _conditioning.infinity_words(bound)}}


def _outside_premise_shapes(fn, structures: dict):
    """The predicate over points that a premised claim leaves out beyond
    its relations: a matrix that does not show a premise's structure
    (`assuming A is positive definite`), or a value without the number of
    axes the signature's shape marker gives its parameter."""
    from .matrices import PROPERTIES
    from .types import shapes_from_signature
    from ._shapes import observed_shape
    axes = {p: len(shape.dims) for p, shape in shapes_from_signature(fn).items()}

    def outside(point: dict) -> bool:
        if any(p in point and PROPERTIES[prop].check(point[p]) is not True
               for p, props in structures.items() for prop in props):
            return True
        for p, ndim in axes.items():
            seen = observed_shape(point.get(p))
            if p in point and (seen is None or len(seen) != ndim):
                return True
        return False
    return outside


def _outside_premise_too(ctx: "_ClaimContext", fn, excluded):
    """`excluded` over points, with a premised claim's
    `_outside_premise_shapes` as well."""
    if not ctx.assumption:
        return excluded
    lacking = _outside_premise_shapes(fn, ctx.premise_structures or {})
    if excluded is None:
        return lacking
    return lambda point: excluded(point) or lacking(point)


def _ranges_over_texts_only(cj_domain) -> bool:
    """Whether a claim binds at least one variable and each ranges over
    texts only: a language of `str` values, or a set of strings,
    admitting no missing value."""
    from .domain import Domain, LanguageRef, _Sentinel
    if not cj_domain:
        return False
    for bound in cj_domain.values():
        pieces = (bound,) if isinstance(bound, LanguageRef) else (
            tuple(bound.pieces) if isinstance(bound, Domain) and not bound.absent
            and not bound.members and bound.policy is None and not any(
                isinstance(v, _Sentinel) for v in bound.excluded) else None)
        if not pieces:
            return False
        for piece in pieces:
            if isinstance(piece, LanguageRef):
                if not _a_language_of_texts(piece):
                    return False
            elif not (isinstance(piece, frozenset) and piece
                      and all(type(v) is str for v in piece)):
                return False
    return True


def _spawn_float_companion(ctx: "_ClaimContext", proven: "Probe", fn,
                           facts, bound_funcs, assumption) -> None:
    """Intent:
        Stage the float companion of a derive proof on `ctx`, and state
        on the proof's own meta what became of it: the companion's
        name, `none (derive:math_only)` for a claim that opted out,
        `none (...)` for a claim a family adjudicates under its own
        name (whichever mechanism proved it), or `none (...)` when the
        claim has no point evaluation against the code.

    Notes:
        Does nothing unless the caller asked for companions
        (`ctx.companion_mode` is "spawn" or "math_only"); the math_only
        opt-out is stated whether or not companions were asked for.
    """
    mode = ctx.companion_mode
    if mode is None:
        return
    if mode == "math_only":
        proven.meta = {**(proven.meta or {}),
                       "mathema.float_companion": "none (derive:math_only)"}
        return
    if _ranges_over_texts_only(ctx.cj_domain):
        proven.meta = {**(proven.meta or {}),
                       "mathema.float_companion":
                           "none (every variable of the claim is a text, so there is "
                           "no float arithmetic to run)"}  # :draft
        return
    if _family_owns_claim(ctx.family):
        # a family claim states a fact about the code itself
        # (determinism, state, safety, structure), not a relation the
        # float sweep could re-execute as the same question
        proven.meta = {**(proven.meta or {}),
                       "mathema.float_companion":
                           "none (a built-in claim decides this claim)"}
        return
    excluded = (_outside_definedness(fn, facts, ctx.cj)
                if ctx.assume_defined else
                # a claim read over the working domain never executes an
                # input f's own guards refuse
                _refused_by_own_guards_at(fn, facts, ctx.cj)
                if ctx.exclude_own_guards else None)
    from . import dimensions as _dims
    from .types import shapes_from_signature
    try:
        resolver = _dims.resolve(facts, shapes_from_signature(fn),
                                 claim_domain=ctx.cj_domain)
    except _dims.DimensionConflict:
        resolver = None
    containers, holes = _admitted_container_points(ctx, facts, resolver)
    missing = _admitted_scalar_points(ctx) + containers

    def run(cj, witness=None):
        return _float_companion(proven, cj, fn, facts,
                                {**ctx.cj_domain, **ctx.receiver},
                                bound_funcs, assum=assumption,
                                budget=ctx.companion_budget,
                                missing=missing, holes=holes,
                                excluded=_outside_premise_too(ctx, fn, excluded),
                                witness=witness)
    found_at: dict = {}
    from .runtime_types._receivers import ReceiverRefused
    try:
        companion = run(ctx.cj, found_at)
    except ReceiverRefused as refused:
        proven.meta = {**(proven.meta or {}),
                       "mathema.float_companion": f"none ({refused})"}
        return

    def run_with(bound):
        line = run(_with_infinity(ctx.cj, bound))
        return line.verdict if line is not None else None
    if companion is not None and companion.verdict == "falsified" \
            and found_at.get("point") is not None \
            and "mathema.proof_contradicted" not in (companion.meta or {}):
        point = found_at["point"]
        # a search for B stands only on a proof; a probe standing in for
        # derive is offered the B its conditioning gives alone
        _settle_infinity_offer(companion, run_with, list(point),
                               ctx.cj_domain,
                               witness=point if proven.verdict == "proven"
                               else None)
    if companion is None:
        proven.meta = {**(proven.meta or {}),
                       "mathema.float_companion":
                           "none (the claim has no point evaluation against "
                           "the code)"}
        return
    proven.meta = {**(proven.meta or {}),
                   "mathema.float_companion": companion.name}
    ctx.companion = companion
    witness = (companion.meta or {}).get("mathema.proof_contradicted")
    if witness:
        # an executed point where the claim is false in exact arithmetic
        # too: the claim is falsified there, and a proof that said
        # otherwise failed (a probe that stood in for derive merely held)
        stood_in = proven.verdict == "holds"
        proven.verdict = "falsified"
        proven.route = "probe"
        # the witness with the reason the companion executed there
        proven.counterexample = companion.counterexample or witness
        proven.condition = None
        proven.sketch = (
            f"the probe's draws held, but at {witness} the claim is false "
            f"in exact arithmetic and in the executed computation"
            if stood_in else
            f"the proof failed: derive reported the claim proven "
            f"({proven.sketch}), but at {witness} it is false in exact "
            f"arithmetic and in the executed computation")
        proven.stratum = {"mathematics": "unsound", "blame": "claim",
                          "witness": witness}
        proven.meta = {**proven.meta,
                       "mathema.corroboration": "reproduced",
                       "mathema.witness_executed": True,
                       **({} if stood_in else
                          {"mathema.proof_contradicted": witness})}


def _same_univariate_region(fn, facts, links) -> "bool | None":
    """Intent:
        Whether the conjunction of `links` and the computed definedness
        region of fn's body are the same set of reals, when both read
        over one and the same parameter; None when that is not the case
        or the comparison does not finish under the fast wall-clock cap.
    """
    import ast as _ast

    import sympy as _sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _WallClockExpired, _with_timeout
    from .grammar import normalize as _normalize
    from .symbolic._base import REL_TEXT, NotSymbolic, _expr_to_sympy

    env = {p: _sympy.Symbol(p, real=True) for p in facts.params}
    ops = {v: k for k, v in REL_TEXT.items()}
    stated = []
    for lhs, rel, rhs in links:
        try:
            left = _expr_to_sympy(_ast.parse(_normalize(lhs), mode="eval").body,
                                  dict(env))
            right = _expr_to_sympy(_ast.parse(_normalize(rhs), mode="eval").body,
                                   dict(env))
        except (NotSymbolic, SyntaxError):
            return None
        if rel not in ops or isinstance(left, tuple) or isinstance(right, tuple):
            return None
        stated.append(ops[rel](left, right))
    gaps: list = []
    computed = list(_definedness_region_structured(fn, facts, gaps))
    if not computed or gaps:
        return None
    region_s, region_c = _sympy.And(*stated), _sympy.And(*computed)
    free = region_s.free_symbols | region_c.free_symbols
    if len(free) != 1:
        return None
    try:
        return bool(_with_timeout(
            lambda: region_s.as_set() == region_c.as_set(),
            FAST_TIMEOUT_SECONDS))
    except (TimeoutError, _WallClockExpired):
        return None
    except Exception:
        return None


def _chained_definedness_proof(family_derive, fn, facts, cj, cj_domain,
                               assumption):
    """Intent:
        Region equivalence for a chained `is_defined` region (`-1 <= x
        <= 1`), which is ONE region, the conjunction of its links:
        proven when the links together match every conjunct of the
        computed definedness region, one link each; undecided
        otherwise, so the probe half decides by execution. None when
        the derive half declines (no source).
    """
    from .symbolic import ProofResult
    if facts.tree is None:
        return None
    same = _same_univariate_region(fn, facts, cj.links)
    if same is True:
        return ProofResult(
            "proven",
            sketch="is_defined: the stated region, the conjunction of its "
                   "links, equals the computed definedness region of the "
                   "current body",
            meta={"mathema.derive_route": "definedness_equivalence"})
    if same is False:
        return ProofResult(
            "undecided",
            sketch="is_defined: the stated region (the conjunction of its "
                   "links) differs from the computed definedness region")
    matched: list = []
    total = None
    for lhs, rel, rhs in cj.links:
        proof = families._call_derive(family_derive, fn, facts, lhs, rhs, rel,
                                    domain=cj_domain,
                                    tolerance=cj.tolerance,
                                    assumption=assumption)
        if proof is None:
            return None
        where = (proof.meta or {}).get("mathema.definedness_conjunct")
        if proof.status != "proven" or not where:
            return ProofResult(
                "undecided",
                sketch=f"is_defined: the stated region (the conjunction "
                       f"of its links) is not shown equal to the computed "
                       f"definedness region: link {lhs} {rel} {rhs} does "
                       f"not match one of its conjuncts")
        matched.append(where[0])
        total = where[1]
    if total is not None and sorted(matched) == list(range(1, total + 1)):
        return ProofResult(
            "proven",
            sketch=f"is_defined: the stated region, the conjunction of its "
                   f"{len(matched)} links, equals the computed definedness "
                   f"region of the current body",
            meta={"mathema.derive_route": "definedness_equivalence"})
    return ProofResult(
        "undecided",
        sketch="is_defined: the stated region (the conjunction of its "
               "links) does not cover the computed definedness region "
               "conjunct for conjunct")


def _bound_callables(cj) -> dict:
    """A claim's bound functions as callables, each reference resolved
    (None for one that does not resolve)."""
    out = {}
    for name, v in (cj.funcs or {}).items():
        try:
            out[name] = v if callable(v) else _resolve_bound_ref(v)
        except AttributeError:
            out[name] = None
    return out


def _text_set_members(bound) -> "list | None":
    """The members of a finite set of strings (a `frozenset`, or a
    domain listing them), or None for any other bound."""
    from .domain import Domain, _is_enumerated, is_sentinel
    if isinstance(bound, frozenset):
        values = [v for v in bound if not is_sentinel(v)]
    elif isinstance(bound, Domain) and _is_enumerated(bound) and not bound.dims:
        values = [v for piece in bound.pieces for v in piece if not is_sentinel(v)]
    else:
        return None
    if not values or not all(isinstance(v, str) for v in values):
        return None
    return sorted(set(values))


def _kinds_the_claim_passes(cj, cj_domain: dict, inner) -> "dict | None":  # :draft
    """Intent:
        `{parameter: kind}` for the plain function `inner`: what each
        parameter holds over every call `f(...)` the claim's two sides
        write, each variable of the claim a number of its bound. None
        unless each call fills every parameter by position with an
        expression read as a finite number that cannot fail to evaluate
        (`finite_number`), and the function takes nothing else.
    """
    import ast
    from ._raise_reading import _union, finite_number, kind_of_bound
    code = inner.__code__
    if code.co_kwonlyargcount or code.co_flags & 0x0C:
        return None
    params = code.co_varnames[:code.co_argcount]
    of_claim = {name: kind_of_bound(bound) for name, bound in (cj_domain or {}).items()}
    found: dict = {}
    for side in (cj.lhs, cj.rhs):
        try:
            tree = ast.parse(side, mode="eval")
        except (SyntaxError, ValueError):
            return None
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            if node.keywords or len(node.args) != len(params):
                return None
            for param, argument in zip(params, node.args):
                kind = finite_number(argument, of_claim, None)
                if kind is None:
                    return None
                found[param] = _union(found[param], kind) if param in found else kind
    return found if len(found) == len(params) and params else None


def _lists_a_missing_value(bound) -> bool:  # :draft
    """Intent:
        Whether a claim's binding lists a missing value as one of its own
        points: a sentinel (`None`, `nan`, `absent`, `missing` in any
        spelling) or a float nan in a finite set, a sentinel in a set
        piece of a domain, or absence a domain admits (`{1.0}|absent`).
    """
    from .domain import Domain, is_sentinel
    if isinstance(bound, frozenset):
        return any(v is None or is_sentinel(v) or (type(v) is float and v != v)
                   for v in bound)
    if isinstance(bound, Domain):
        return bool(bound.absent) or any(
            isinstance(piece, frozenset) and _lists_a_missing_value(piece)
            for piece in bound.pieces)
    return False


def _through_a_wrapper_that_only_catches(ctx: "_ClaimContext", fn) -> "Probe | None":  # :draft
    """Intent:
        The proven row for a comparison of values claimed on a wrapper
        that returns the wrapped function's own value wherever that
        function returns (`only_catches`), or None. Two things are shown
        of the wrapped function over the claim's whole domain: derive
        proves the claim itself on it, as its own claim through every
        gate of the derive stage; and no step of its body can raise in
        Python's float and integer arithmetic at the values the claim
        passes (`step_that_may_raise`). With both, the wrapper returns
        the function's values and the claim holds on it.

    Notes:
        derive's proof of a value claim reasons over real numbers and
        says nothing where a call raises (a float power or `math.exp`
        past the largest float), which is where the wrapper returns an
        `except` clause's value: so the second part is read from the
        body, never from a derive proof. Not attempted for a claim with a
        premise, a tolerance, bound functions, a family of its own, a
        negation, or one that assumes the function is defined or sets its
        own guards aside: those are proofs over part of the domain.

        Where derive falsifies the claim on the wrapped function, the
        point it names is kept on `ctx.wrapped_witness` for the probe to
        run the wrapper at; nothing is concluded from it here.

        Not attempted where the claim's domain lists a missing value
        (`_lists_a_missing_value`): derive's proof on the wrapped function
        accepts a raise there, which is where the wrapper returns an
        `except` clause's value instead, so the listed point is judged by
        running it on the wrapper.
    """
    from ._raise_reading import step_that_may_raise
    from .symbolic._base import only_catches
    cj = ctx.cj
    if cj.relation not in ("==", "!=", "<=", ">=", "<", ">") or cj.route not in ("derive", "best") \
            or ctx.family is not None or ctx.extra or ctx.assumption is not None \
            or ctx.assume_defined or ctx.exclude_own_guards or cj.tolerance is not None \
            or cj.negated or getattr(cj, "funcs", None):
        return None
    inner = only_catches(fn)
    if inner is None or not any(re.search(r"\bf\(", side) for side in (cj.lhs, cj.rhs)):
        return None
    if any(_lists_a_missing_value(bound) for bound in (ctx.cj_domain or {}).values()):
        return None
    try:
        (row,) = check_conjectures(inner, [_dc_replace(cj, route="derive")])
    except Exception:
        return None
    if row.verdict == "falsified":
        ctx.wrapped_witness = _stated_point(row.counterexample)
        return None
    if row.verdict != "proven" or not str(row.route or "").startswith("derive"):
        return None
    kinds = _kinds_the_claim_passes(cj, ctx.cj_domain, inner)
    if kinds is None or step_that_may_raise(inner, kinds) is not None:
        return None
    name = getattr(fn.__code__, "co_qualname", fn.__code__.co_name)
    return Probe(
        cj.name, ctx.statement, "proven", route="derive", note=ctx.note,
        # :draft
        sketch=(f"the wrapper `{name}` returns what `{inner.__name__}` returns "
                f"wherever it returns; derive proves of `{inner.__name__}` the same "
                f"claim ({row.sketch or row.route}), and no step of its body can raise "
                f"in float arithmetic over the claim's domain, so it returns on the "
                f"whole domain"),
        meta={"mathema.derive_route": "derive"})


def _literal_fraction(literal: str):
    """The rational a number literal writes, or None."""
    from decimal import Decimal, InvalidOperation
    from fractions import Fraction
    try:
        return Fraction(Decimal(literal))
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _writes_an_end_no_double_holds(cj_domain: dict) -> bool:
    """Whether an interval end of the claim's domain is a number written
    that no double holds (`domain.written_end`): its computation line
    runs at the doubles the function receives, beside the mathematics."""
    from .domain import Interval, written_end
    for bound in (cj_domain or {}).values():
        for piece in getattr(bound, "pieces", None) or (bound,):
            if isinstance(piece, Interval) and len(piece) == 2 and (
                    written_end(piece, 0) is not None
                    or written_end(piece, 1) is not None):
                return True
    return False


def _with_written_ends(cj_domain: dict) -> dict:
    """Intent:
        `cj_domain` with each interval end a double does not hold
        (`domain.written_end`) as the rational written, for derive to
        read exactly.
    """
    import dataclasses

    import sympy

    from .domain import Domain, Interval, written_end

    def exact(piece):
        if not (isinstance(piece, Interval) and len(piece) == 2):
            return piece
        written = (written_end(piece, 0), written_end(piece, 1))
        if written == (None, None):
            return piece
        out = Interval(*(sympy.Rational(w.numerator, w.denominator)
                         if w is not None else v
                         for w, v in zip(written, piece)),
                       closed_lo=piece.closed_lo, closed_hi=piece.closed_hi)
        out.exact_lo, out.exact_hi = written
        return out

    out: dict = {}
    for p, bound in (cj_domain or {}).items():
        if isinstance(bound, Domain):
            out[p] = dataclasses.replace(
                bound, pieces=tuple(exact(q) for q in bound.pieces))
        else:
            out[p] = exact(bound)
    return out


def _adjudicate_derive(ctx: "_ClaimContext", fn, facts,
                       extensive: bool) -> "Probe | None":
    """Intent:
        The derive stage: a registered family's own derive route first,
        then the eligibility gate, then the ordinary
        `try_prove`/`try_prove_raises` attempt, mapping the proof result
        to a Probe. `None` means route="best" fell through undecided;
        the probe stage gets its turn.

    Notes:
        Only ever called for route in ("derive", "best") (or the
        retired "auto" spelling skips loudly as an unknown route);
        `ctx.family` is already resolved by the orchestration loop.
    """
    cj, statement, note = ctx.cj, ctx.statement, ctx.note
    exact_law = False
    cj_domain, family = ctx.cj_domain, ctx.family
    # derive reads each domain end as the number written; an end with
    # more digits than a double carries keeps derive from deciding the
    # claim (below), and is read as before
    written_domain = _with_written_ends(cj_domain)
    from .symbolic._base import call_keywords
    from .symbolic._prove import suspended_call_refusal
    with call_keywords(cj.lhs if cj.relation == "raises" else None):
        suspended = suspended_call_refusal(fn)
    if suspended is not None:
        through = _through_a_wrapper_that_only_catches(ctx, fn)  # :draft
        if through is not None:
            return through
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=f"{note}; {suspended}".lstrip("; "),
            meta={"mathema.derive_status": "unsupported"})
        return None
    # A registered family's own "derive" route is tried before
    # the ordinary derive_ineligible check below; it doesn't
    # go through try_prove()'s lhs/rhs machinery at all (a
    # completely separate function, e.g. is_numerically_stable's
    # pole-vs-domain check), so a funcs-bound claim that would
    # otherwise be unconditionally derive_ineligible can still
    # get a real derive attempt this way.
    # the claim's premises, in the (lhs, relation, rhs) form every derive
    # entry point takes. Computed here rather than further down because
    # the family route below is a derive attempt like any other, and a
    # premise the route never sees is a premise silently dropped: the
    # claim then gets adjudicated over a region its author excluded.
    assumption = (None if ctx.assumption is None else
                  [(a.lhs, a.relation, a.rhs) for a in ctx.assumption])
    # a premise joined by `or` is read only point by point: the symbolic
    # routes read each premise as one relation, so a finite domain is
    # swept and any other is left to the probe
    joined_by_or = any(a.relation == "or" for a in ctx.assumption or ())
    built = _receiver_premises(fn, facts)
    if built:
        # derive ranges over the instances the receiver's class builds
        assumption = (assumption or []) + built
        note = (f"{note}; derive reads {facts.params[0]} over the instances "
                f"its class builds ("
                + ", ".join(f"{a} {r} {b}" for a, r, b in built) + ")").lstrip("; ")
    refused = _guard_refuses_part_of_the_claim(ctx, fn, facts)
    if refused is not None:
        # the guard is the function's domain: a claim reaching inputs it
        # refuses is not the mathematics of the body alone, and the
        # executed guard decides it
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=f"{note}; {refused}",
            meta={"mathema.derive_status": "undecided"})
        return None
    as_values = ctx.bound_as_values or _bound_as_values(fn, facts, cj_domain)
    if as_values:
        # the body's lift reads each of these as a sequence, while the
        # claim draws its value
        names = ", ".join(as_values)
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=(f"{note}; the claim binds the value of {names}, which "
                  f"the body reads as a sequence").lstrip("; "),
            meta={"mathema.derive_status": "undecided"})
        return None
    as_f = _with_own_name_as_f(ctx, fn)
    # a name the claim binds or the function takes is a variable, not
    # the constant it may also spell
    variables = _claim_variables(as_f.cj, facts)
    non_real = sorted(set(_non_real_literal_args(as_f.cj.lhs, variables)
                          + _non_real_literal_args(as_f.cj.rhs or "", variables)
                          + [arg for a, _r, b in (as_f.cj.links or [])
                             for arg in (_non_real_literal_args(a, variables)
                                         + _non_real_literal_args(b or "",
                                                                  variables))]))
    as_f_premises = assumption
    if as_f is not ctx:
        as_f_premises = (None if as_f.assumption is None else
                         [(a.lhs, a.relation, a.rhs) for a in as_f.assumption])
        if built:
            as_f_premises = (as_f_premises or []) + built
    named = (_named_value_call(as_f, fn, facts, as_f_premises, statement, note)
             if non_real else None)
    if isinstance(named, Probe):
        return named
    exact = (_raise_read_at_named_values(as_f, fn, facts)
             if non_real and named != "unread" else None)
    if non_real and named != "unread" and (exact is None
                                           or exact.status != "proven"):
        # a call passing None is one concrete call that
        # derive's real symbols do not model, so running it decides
        unread = (f"; {exact.sketch}" if exact is not None and exact.sketch
                  and exact.status in ("undecided", "unliftable") else "")
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=(f"{note}; the claim calls f with {', '.join(non_real)}, "  # :draft
                  f"which derive does not read as a real number, so the "
                  f"call is run{unread}").lstrip("; "),
            meta={"mathema.derive_status": "undecided"})
        return None
    listed_infinities = (_listed_infinite_members(as_f.cj)
                         if cj.relation != "raises"
                         and cj.relation not in routes.examine_predicates()
                         else {})
    if listed_infinities:
        # derive reads each variable as a real number, so an infinity a
        # set lists is a point it does not model: the point is run, and
        # the rest of the claim is left to the probe
        failed, ran = _listed_infinity_run(as_f, fn, facts, statement,
                                           listed_infinities, as_f_premises)
        if failed is not None:
            return failed
        shown = ", ".join(_fmt_point({p: v}, [p])
                          for p, vs in listed_infinities.items() for v in vs)
        held = (f"; the listed {'value' if len(ran) == 1 else 'values'} "  # :draft
                f"{', '.join(ran)} held where run" if ran else "")
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=(f"{note}; the claim's domain lists {shown}, which derive "  # :draft
                  f"does not read as a real number, so it is run{held}"
                  ).lstrip("; "),
            meta={"mathema.derive_status": "undecided"})
        return None
    family_derive = (families._routes_of(family).get("derive")
                     if family is not None and not joined_by_or else None)
    # literals a double does not read exactly reach only the ordinary
    # prover exactly (`exact_literal_text`); every other derive route
    # reads the parsed doubles, so it does not decide such a claim
    overlong_all = overlong_literals(cj.raw or "")
    overlong_reason = (f"{', '.join(overlong_all)} has more digits than a "
                       f"double carries, and the proof reads every number "
                       f"exactly as written, so it does not decide this "
                       f"claim")
    if overlong_all and family_derive is not None:
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=f"{note}; {overlong_reason}",
            meta={"mathema.derive_status": "undecided"})
        return None
    reserved = families._attribute(family, "reserved")
    if reserved:
        # a family defined but not adjudicated in this release: the
        # derive half reports skipped with the reason, and the probe
        # half says the same
        ctx.derive_undecided = Probe(
            cj.name, statement, "skipped", route=None,
            note=f"{note}; {reserved}",
            meta={"mathema.derive_status": "unsupported"})
        return None
    if family_derive is not None and isinstance(cj.tolerance, ToleranceKind):
        # a family's derive route reads the tolerance as one number
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=f"{note}; the {families.claim_base_name(cj.name)} "
                 f"family's proof reads the tolerance as one number, and "
                 f"{cj.tolerance.text()} is a kind, so the probe decides "
                 f"it",
            meta={"mathema.derive_status": "undecided"})
        return None
    if (family_derive is not None and cj.links
            and region_row_kind(cj.name) == "is_defined"):
        family_proof = _chained_definedness_proof(
            family_derive, fn, facts, cj, cj_domain, assumption)
    else:
        with _lengths_scope(cj, family, facts):
            family_proof = (families._call_derive(family_derive, fn, facts,
                                                cj.lhs, cj.rhs, cj.relation,
                                                domain=cj_domain,
                                                tolerance=cj.tolerance,
                                                assumption=assumption)
                            if family_derive is not None else None)
    if (family_proof is not None
            and (family_proof.status == "proven"
                 or family_proof.status == "undecided" and not assumption
                 and _all_plain_scalars(facts, cj_domain))
            and "is_defined" in (region_row_kind(cj.name), cj.relation)):
        family_proof = _definedness_at_listed_missing(ctx, fn, facts,
                                                      cj_domain, family_proof)
        # a disproof this step made is mathema's own run at a listed
        # missing value, whichever family answered before it
        ran_listed = family_proof.status == "disproven"
    else:
        ran_listed = False
    by_core = ran_listed or (family_derive is not None
                             and families._is_core(family_derive))
    if (family_proof is not None and family_proof.status == "disproven"
            and (cj.negated or cj.relation not in _COMPARISON_RELATIONS)
            and not (by_core and family_proof.meta.get("mathema.witness_certified"))
            and not witness_was_run(family_proof.meta, by_core)):
        # a disproof whose counterexample mathema did not execute decides
        # neither the claim nor its negation: the claim's own verdict is
        # unknown, and the probe stage decides
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            sketch=family_proof.sketch,
            note=(f"{note}; derive found a disproof but the family's "  # :draft
                  f"counterexample ({family_proof.counterexample}) was not "
                  f"run, and a falsification needs a run of the code that "
                  f"shows it").lstrip("; "),
            meta={"mathema.derive_status": "undecided",
                  **unrun_witness_meta(_provenance_meta(family_proof))})
        return None
    if family_proof is not None and cj.negated:
        # the not-form: a decided positive claim decides its negation
        # the other way (the falsifying witness IS the proof); an
        # undecided one stays undecided.
        if family_proof.status == "proven":
            family_proof = replace_proof(family_proof, "disproven",
                                         "the positive claim is proven, so its "
                                         "negation is falsified: " + (family_proof.sketch or ""))
        elif (family_proof.status == "disproven"
              and not _executed_disproof(family_proof, by_core)):
            family_proof = _unexecuted_negation(family_proof, cj)
        elif family_proof.status == "disproven":
            family_proof = replace_proof(family_proof, "proven",
                                         "the positive claim is falsified, and that "
                                         "evidence proves the negation: "
                                         + (family_proof.counterexample or family_proof.sketch or ""))
    if (family_proof is None and family_derive is not None
            and region_row_kind(cj.name)):
        # a region row the family's derive half declined: is_defined
        # with no source to compute a definedness region from, or a
        # computation family whose region is a fact about the
        # executed computation (P9); either way the claim is
        # adjudicated by execution in the probe stage, never read as
        # an ordinary relation over the parameters
        why = ("the target has no Python source, so there is no "
               "definedness region to compare"
               if region_row_kind(cj.name) == "is_defined" else
               f"{region_row_kind(cj.name)} is a computation fact, "
               f"established by execution alone")
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            note=f"{note}; {why}",
            meta={"mathema.derive_status": "unsupported"})
        return None
    if (family_proof is not None and family_proof.status == "proven"
            and cj.name == "is_defined"
            and (family_proof.meta.get("mathema.definedness_conjunct")
                 or [0, 1])[1] > 1):
        # an unindexed restriction names the WHOLE region; matching one
        # conjunct of several decides nothing, and execution does
        k, n = family_proof.meta["mathema.definedness_conjunct"]
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            sketch=family_proof.sketch,
            note=f"{note}; the stated region is conjunct {k} of the "
                 f"{n} in the computed region, not all of it (index "
                 f"the row, is_defined[{k}], to state one conjunct)",
            meta={"mathema.derive_status": "undecided"})
        return None
    if family_proof is not None and family_proof.status == "proven":
        return Probe(cj.name, statement, "proven",
                     sketch=family_proof.sketch, note=note,
                     condition=family_proof.quantifier, route="derive",
                     meta=_provenance_meta(family_proof))
    if family_proof is not None and family_proof.status == "disproven" \
            and cj.relation in _COMPARISON_RELATIONS \
            and not witness_was_run(family_proof.meta, by_core):
        # a value claim's disproof needs an executed witness whatever
        # the claim is named: it is decided as the same claim under any
        # other name is, by the ordinary derive route and its
        # corroboration
        family_proof = None
    certificate = (family_proof.meta.get("mathema.witness_certified")
                   if family_proof is not None
                   and family_proof.status == "disproven" else None)
    if certificate:
        from .gates import _certified_exact_run
        outcome, words = _certified_exact_run(family_proof, fn, facts,
                                              cj_domain)
        family_proof.meta["mathema.witness_exact_run"] = outcome
        if outcome != "reproduced":
            ctx.derive_undecided = Probe(
                cj.name, statement, "unknown", route="derive",
                sketch=family_proof.sketch,
                note=(f"{note}; derive found this claim false, {certificate}, "
                      f"but a run of the function on the exact values does "
                      f"not reproduce it: {words}; the verdict stays "
                      f"unknown").lstrip("; "),
                meta={"mathema.derive_status": "undecided",
                      "mathema.corroboration": "uncorroborated",
                      **_provenance_meta(family_proof)})
            return None
    if family_proof is not None and family_proof.status == "disproven":
        return Probe(cj.name, statement, "falsified", route="derive",
                     sketch=family_proof.sketch,
                     counterexample=family_proof.counterexample, note=note,
                     meta=_provenance_meta(family_proof))
    if (family_proof is not None
            and family_proof.meta.get("mathema.corroboration") == "uncorroborated"
            and region_row_kind(cj.name) is None):
        # a family disproof the executed code did not reproduce: the
        # claim's own verdict is unknown with the engine-bug flag, and
        # like any unknown it is superseded by real empirical evidence,
        # so the flagged report is stashed and the probe stage decides
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            sketch=family_proof.sketch,
            note=f"{note}; derive could not decide it",
            meta={"mathema.derive_status": "undecided",
                  **_provenance_meta(family_proof)})
        return None
    if family_proof is not None and region_row_kind(cj.name):
        # region equivalence undecided: the claim is adjudicated by
        # execution in the probe stage (the family's own probe half,
        # which reads the region, never the ordinary prover or sampler,
        # which would ask whether the stated relation is TRUE)
        ctx.derive_undecided = Probe(
            cj.name, statement, "unknown", route="derive",
            sketch=family_proof.sketch,
            note=f"{note}; region equivalence undecided",
            meta={"mathema.derive_status": "undecided",
                  **_provenance_meta(family_proof)})
        return None
    # a body that calls library functions reads, through their
    # definition rows, in the grammar's own words; a claim about it is
    # then decided as mathematics (sums over a symbolic length, or the
    # matrix algebra). A route that does not apply returns None; one
    # that applies but does not decide leaves its reason as the derive
    # note should nothing below decide the claim either.
    definitions_hint = None
    if not ctx.assume_defined and not overlong_all and not joined_by_or:
        from .definitions import prove_through_definitions
        dproof = prove_through_definitions(
            cj, fn, facts, cj_domain, assumption,
            ctx.premise_structures, extensive)
        if dproof is not None and dproof.status == "proven":
            # trusted definition rows are axioms; a row only verified
            # by execution is evidence and caps the proof at holds
            from .definitions import rows_sketch
            capped, sketch = rows_sketch(
                (dproof.meta or {}).get("mathema.definitions") or [],
                dproof.sketch)
            proven = Probe(cj.name, statement,
                           "holds" if capped else "proven",
                           sketch=sketch, note=note,
                           condition=dproof.quantifier, route="derive",
                           meta=_provenance_meta(dproof))
            listed = _listed_sentinels_fail(ctx, fn, facts, cj_domain,
                                            _bound_callables(cj), assumption or [],
                                            statement, note)
            proven = _with_listed_sentinels(proven, listed)
            if proven.verdict == "falsified":
                return proven
            _spawn_float_companion(ctx, proven, fn, facts,
                                   _bound_callables(cj), assumption or [])
            return proven
        if dproof is not None and dproof.status == "disproven":
            falsified = Probe(cj.name, statement, "falsified",
                              route="derive", sketch=dproof.sketch,
                              counterexample=dproof.counterexample,
                              note=note, meta=_provenance_meta(dproof))
            return _receiver_witness_held(
                _corroboration_gate(falsified, dproof, cj, fn, facts,
                                    {**cj_domain, **ctx.receiver},
                                    _bound_callables(cj),
                                    assum=assumption or []), dproof, fn)
        if dproof is not None and dproof.sketch:
            definitions_hint = dproof.sketch
    # a claim over vectors or matrices (an `R^n`/`R^(m,n)` domain, a
    # Vec/Mat or structure marker, a vector, matrix or table runtime
    # type) that uses one as a value is an identity of linear algebra,
    # decided by sympy's matrix algebra and never by the scalar route,
    # which would read each vector or matrix as one number. A structure
    # marker or an `assuming A is symmetric` premise becomes a sympy
    # assumption. A proof stands as the verdict; anything else is the
    # honest unknown on route="derive" and, on route="best", falls to
    # the probe stage, which evaluates vectors and matrices as arrays.
    ranks = _claim_array_ranks(cj_domain, fn, facts)
    premise_sides = [s for a in (ctx.assumption or ())
                     for s in (a.lhs, a.rhs) if s]
    callables = frozenset({"f"}) | frozenset(cj.funcs or ())
    array_uses = linalg.array_value_uses(
        _claim_sides(cj) + premise_sides, ranks, callables)
    from .symbolic import matrix_param_dims
    from .types import shapes_from_signature, structures_from_signature
    _shapes = shapes_from_signature(fn)
    matrix_claim = bool(matrix_param_dims(cj_domain, _shapes)) \
        and mentions_matrix_ops(*_claim_sides(cj))
    if array_uses or matrix_claim:
        mproof = None
        from .symbolic._matrix_lemmas import structure_properties
        if (not cj.negated and not cj.links and not overlong_all
                and not joined_by_or
                and (cj.relation in ("==", "~=", ">", ">=", "<", "<=", "!=")
                     or cj.relation in structure_properties())):
            _structs = dict(structures_from_signature(fn))
            for _pp, _props in (ctx.premise_structures or {}).items():
                _structs[_pp] = tuple(sorted(
                    set(_structs.get(_pp, ())) | set(_props)))
            mproof = try_prove_matrix(cj.lhs, cj.rhs, cj.relation, facts,
                                      cj_domain, _shapes, _structs,
                                      premises=assumption)
            if mproof is not None and mproof.status == "proven":
                return Probe(cj.name, statement, "proven",
                             sketch=mproof.sketch, note=note, route="derive",
                             meta=_provenance_meta(mproof))
        why = ("derive could not decide the matrix identity" if matrix_claim
               else f"derive could not decide the claim over the "
                    f"{'vector or matrix' if len(array_uses) == 1 else 'vectors or matrices'} "
                    f"{', '.join(array_uses)}")
        if definitions_hint is not None:
            why = definitions_hint
        unknown = Probe(
            cj.name, statement, "unknown", route="derive",
            sketch=(mproof.sketch if mproof is not None else None),
            note=f"{note}; {why}",
            meta={"mathema.derive_status":
                  (mproof.status if mproof is not None else "unliftable")})
        # route "best" takes the probe's evidence over this unknown;
        # route "derive" takes only a counterexample the probe executes
        ctx.derive_undecided = unknown
        return None
    no_ordinary_derive = cj.relation in routes.examine_predicates()
    # a multi-function claim now derives: each bound function lifts to
    # its own closed form inside try_prove (funcs= below). Only the
    # shapes with no ordinary derive machinery at all stay ineligible
    # (the predicate relations, and raises(...); whose call must be a
    # bare f(...) anyway).
    derive_ineligible = no_ordinary_derive or \
        (bool(ctx.extra) and cj.relation == "raises")
    if derive_ineligible:
        if no_ordinary_derive:
            # the registered family declined and there is no ordinary
            # derive route for this predicate: the claim's own verdict
            # is unknown, but empirical evidence supersedes an unknown;
            # stash the would-be report (feeds the cross-route trail),
            # which route "best" takes to the probe stage (the predicate
            # families all have probe routes) and route "derive" reports.
            ctx.derive_undecided = Probe(
                cj.name, statement, "unknown", route="derive",
                note=f"{note}; the built-in claim {cj.relation} could not "
                     f"decide it, and derive has no other way to read it",
                meta={"mathema.derive_status": "unsupported"})
            return None
        if cj.route == "derive":
            # a multi-function raises claim isn't uncertain, this route
            # structurally doesn't support that shape at all, so it
            # stays the plain "skipped" every other structural-mismatch
            # skip in this function uses.
            return Probe(cj.name, statement, "skipped", route=cj.route,
                         note=f"{note}; derive cannot yet read a raises "
                              f"claim over several functions, so on the derive "
                              f"route it stays unknown; to run the code "
                              f"instead, state it with route: best")
        # route == "best" and derive-ineligible: fall through to the
        # probe stage, same as an ordinary probe claim.
        return None
    bound_funcs: dict = {}
    if ctx.extra:
        try:
            bound_funcs = {name: (v if callable(v) else _resolve_bound_ref(v))
                          for name, v in cj.funcs.items()}
        except AttributeError:
            bound_funcs = dict.fromkeys(cj.funcs)
        if any(v is None for v in bound_funcs.values()):
            unresolved = sorted(n for n, v in bound_funcs.items() if v is None)
            if cj.route == "derive":
                return Probe(cj.name, statement, "skipped:misspecified",
                             route=cj.route,
                             note=_unresolved_bound_note(cj, fn, unresolved,
                                                         note),
                             meta={"mathema.invalid_conjecture": True})
            # route == "best": the probe stage reports its own skip
            return None
    language_params = sorted(p for p, b in cj_domain.items()
                             if getattr(b, "base_type", None) == "L")
    row_domain, row_reason = (_row_lift_domain(fn, facts, cj_domain)
                              if language_params else (None, ""))
    if joined_by_or:
        from .symbolic._proof_support import ProofResult
        proof = ProofResult(
            "unliftable",
            sketch="derive reads each premise as one relation, and "
                   "this one joins relations with `or`, so it is decided "
                   "point by point")
    elif cj.relation in ("in", "not in"):
        # membership is decided by execution: the lift has no reading
        # of a value's membership in a language or a set
        from .symbolic._proof_support import ProofResult
        proof = ProofResult(
            "unliftable",
            sketch=f"derive cannot read membership in a language or a "
                   f"set, so `{cj.relation}` is decided by running the "
                   "code")
    elif language_params and row_domain is not None:
        # every language-bound parameter is a SCHEMA language and the
        # body reads only numeric fields of it (or a text field through
        # len()): each field read is one symbol bounded by its field
        # domain, a claim-level `o.field` binding overriding, and the
        # ordinary prover runs
        from .symbolic._base import row_fields
        # a categorical field is not a symbol: the proof is split on its
        # levels, one case per combination, each case binding the field
        # to its one level so the branches reading it settle
        levels = {k: v for k, v in row_domain.items()
                  if _categorical_levels(v) is not None}
        numeric = {k: v for k, v in row_domain.items() if k not in levels}

        def prove_case(case: dict):
            # each row-bound parameter expands into exactly the numeric
            # field keys bounded above, whatever class its rows are
            with row_fields({p: [k for k in numeric if k.startswith(f"{p}.")]
                             for p in language_params}):
                return try_prove(fn, facts, exact_literal_text(cj.lhs),
                                 exact_literal_text(cj.rhs), cj.relation,
                                 domain={**numeric, **cj_domain, **case},
                                 tolerance=cj.tolerance,
                                 extensive=extensive, funcs=bound_funcs or None,
                                 assumption=assumption,
                                 assume_defined=ctx.assume_defined,
                                 exclude_own_guards=ctx.exclude_own_guards)
        exact_law = True
        proof = (prove_case({}) if not levels
                 else _level_split_proof(levels, prove_case))
    elif language_params:
        # a string or structured value has no symbolic reading, and a
        # real symbol standing in for one would prove real-only facts
        # it does not have, so the lift is declined outright unless the
        # language supplies its own derive strategy; a FINITE language
        # is still swept point by point by the brute-force fallback
        # below, which is the one derive mechanism it admits
        from .symbolic._proof_support import ProofResult
        proof = _validator_proof(cj, fn, cj_domain)
        if proof is not None and proof.status == "holds":
            # the claim holds on stated definitions: evidence, not a proof
            meta = dict(proof.meta)
            return Probe(cj.name, statement, "holds", route="probe",
                         n=meta.pop("mathema.comparisons", 0), note=proof.sketch,
                         sketch=proof.sketch, condition=proof.quantifier, meta=meta)
        proof = proof \
            or _language_strategy_proof(cj, fn, bound_funcs, cj_domain,
                                        extensive) or ProofResult(
            "unliftable",
            sketch=(row_reason if row_reason.startswith("derive cannot read the function") else
                    "derive cannot read " + ", ".join(language_params)
                    + ", a string or structured value from a language "
                    "domain (it decides only a finite language, member by "
                    "member)"))
    elif cj.relation == "raises":
        # only ever reachable via domain-conditioned branch
        # pruning, a raises claim with no domain specific
        # enough to settle which branch runs comes back
        # unliftable from try_prove_raises itself, same as any
        # other undecidable derive claim.
        proof = try_prove_raises(fn, facts, cj.lhs, cj.rhs or None,
                                 domain=cj_domain,
                                 bound_names=frozenset(bound_funcs or ()),
                                 missing=ctx.missing)
    else:
        exact_law = True
        with _lengths_scope(cj, family, facts):
            proof = try_prove(fn, facts, exact_literal_text(cj.lhs),
                              exact_literal_text(cj.rhs), cj.relation,
                              domain=written_domain, tolerance=cj.tolerance,
                              extensive=extensive, funcs=bound_funcs or None,
                              assumption=assumption,
                              assume_defined=ctx.assume_defined,
                              exclude_own_guards=ctx.exclude_own_guards)
        if proof.status == "proven" and assumption:
            unvalued = _premise_part_maybe_unvalued(
                assumption, cj_domain, fn, _own_names(cj, fn))
            if unvalued is not None:
                with _lengths_scope(cj, family, facts):
                    bare = try_prove(fn, facts, exact_literal_text(cj.lhs),
                                     exact_literal_text(cj.rhs), cj.relation,
                                     domain=written_domain,
                                     tolerance=cj.tolerance,
                                     extensive=extensive,
                                     funcs=bound_funcs or None,
                                     assume_defined=ctx.assume_defined,
                                     exclude_own_guards=ctx.exclude_own_guards)
                if bare.status != "proven":
                    from .symbolic._proof_support import ProofResult
                    proof = ProofResult(
                        "undecided",
                        sketch=f"derive read the premise where it has a "  # :draft
                               f"value, and the premise part {unvalued} "
                               f"may have none at some point of the "
                               f"domain, where the claim is not shown to "
                               f"hold, so it is decided point by point")
        if definitions_hint is not None \
                and proof.status in ("undecided", "unliftable"):
            from .symbolic._proof_support import ProofResult
            proof = ProofResult(proof.status, sketch=definitions_hint,
                                meta=dict(proof.meta))
    def _brute_force_fallback():
        """A claim quantified over a FINITE declared domain needs no
        symbolic argument: visiting every point the domain admits
        settles it outright. Tried only where the symbolic routes left
        no reliable verdict, so nothing they decided can move."""
        from ._brute_force import brute_force_proof
        from ._timeout import EXTENSIVE_TIMEOUT_SECONDS, _with_timeout
        from .runtime_types import calling
        try:
            return _with_timeout(
                lambda: brute_force_proof(cj, calling(fn, facts), facts,
                                          cj_domain,
                                          bound_funcs,
                                          assumption=assumption or [],
                                          resolution=ctx.missing),
                EXTENSIVE_TIMEOUT_SECONDS)
        except TimeoutError:
            # an unfinished sweep covers only a prefix of the domain,
            # which settles nothing
            return None

    depth_refusal = (proof.meta or {}).get("mathema.recursion_depth")
    if depth_refusal is not None:
        # the computation cannot recurse deep enough to cover this
        # domain, so a sweep of it would walk into the same stack limit
        # (or, for a branching recursion, run exponentially long first).
        # The refusal stands; an executed witness at the domain's top
        # turns it into the falsification the raise rule calls for.
        witnessed = _recursion_depth_witness(ctx, fn, facts, bound_funcs,
                                             assumption or [], proof, note)
        if witnessed is not None:
            return witnessed
    elif proof.status in ("undecided", "unliftable"):
        swept = _brute_force_fallback()
        beyond = _beyond_precision_row(cj, statement, note, swept)
        if beyond is not None:
            _computation_line(ctx, facts, swept.meta)
            return beyond
        if swept is not None and swept.meta.get("mathema.sweep_holds") \
                and swept.meta.get("mathema.sweep_inexact") \
                and cj.route == "derive":
            # every point executed and agreed, but some only inexactly:
            # no proof, and on the derive route no holds either; the
            # probe's falsifier still runs
            _computation_line(ctx, facts, swept.meta)
            ctx.derive_undecided = Probe(
                cj.name, statement, "unknown", route="derive",
                sketch=swept.sketch,
                note=(f"{note + '; ' if note else ''}the sweep ran every "
                      f"point of the finite domain and is no proof"),
                meta={"mathema.derive_status": "undecided",
                      **_provenance_meta(swept)})
            return None
        if swept is not None and swept.meta.get("mathema.sweep_holds"):
            # every point executed and agreed, over a function the strict
            # examination could not show pure: holds, never proven
            _computation_line(ctx, facts, swept.meta)
            return Probe(cj.name, statement, "holds", route="derive:brute_force",
                         sketch=swept.sketch,
                         note=f"{note + '; ' if note else ''}{swept.sketch}",
                         meta=_provenance_meta(swept))
        if swept is not None:
            proof = swept
    from collections import Counter
    overlong = Counter(overlong_literals(cj.raw or ""))
    if exact_law:
        # the law's own literals reached the proof exactly, and so did
        # each domain end written as a rational
        overlong -= Counter(overlong_literals(cj.lhs or "")
                            + overlong_literals(cj.rhs or ""))
        carried = {abs(e) for bound in cj_domain.values()
                   for piece in getattr(bound, "pieces", (bound,))
                   for e in (getattr(piece, "exact_lo", None),
                             getattr(piece, "exact_hi", None))
                   if e is not None}
        overlong -= Counter(lit for lit in list(overlong.elements())
                            if _literal_fraction(lit) in carried)
    overlong = list(overlong)
    if overlong and proof.status in ("proven", "disproven"):
        # the parse read these literals as the nearest double, a
        # different number from the one written, so a symbolic verdict
        # on the parsed claim is not a verdict on the written one
        from .symbolic._proof_support import ProofResult
        proof = ProofResult(
            "undecided",
            sketch=(f"{', '.join(overlong)} has more digits than a double "
                    f"carries, and the proof reads every number exactly as "
                    f"written, so it does not decide this claim"))
    inlined = getattr(facts, "_inlined_globals", None)
    if inlined:
        # the lift read module-level constants as their current
        # values: state that explicitly (their exact values also ride
        # the record's dependency section, where the freshness sweep
        # watches them)
        note = (note + "; module constants read when it was checked: "
                + ", ".join(f"{k} = {v!r}"
                            for k, v in sorted(inlined.items())))
    if proof.status == "proven":
        # record-schema.md's own `route` field, an open string,
        # names the mechanism that actually won: a proof the fast
        # single-context attempt closed is plain "derive" even when
        # the caller had opted into extensive, and "derive:extensive"
        # states that one of the wider mechanisms (a ladder rung, the
        # case-split fallback, the widened-cap retry) actually decided
        # it. The one wider mechanism that stays plain "derive" is the
        # guard-boundary domain split, which is default-path and cheap.
        mechanism = proof.meta.get("mathema.derive_route")
        if proof.meta.get("mathema.derive_strategy") is not None:
            # a language's own strategy decided it, named by the
            # mechanism it states
            route = f"derive:{mechanism or 'language'}"
        elif mechanism is not None and mechanism.startswith("brute_force"):
            # a different kind of evidence from the wider symbolic
            # mechanisms, not a wider version of them: every point of a
            # finite region was visited. It gets its own subroute so a
            # reader can tell the two apart at a glance;
            # `brute_force:within_float64` names a sweep some point of
            # which was decided in float64 only, and its sketch states
            # the cap in the note
            route = f"derive:{mechanism}"
            if mechanism.endswith(":within_float64"):
                note = f"{note}; {proof.sketch}".lstrip("; ")
        else:
            route = ("derive:extensive"
                    if mechanism is not None and mechanism not in ("domain_split", "smt")
                    else "derive")
        meta = _provenance_meta(proof)
        derive_lines = _derive_line_coverage(fn, facts, cj_domain)
        if derive_lines is not None:
            # per-branch attribution for the implementation-coverage pass:
            # a domain-restricted proof covers only its reachable branches.
            meta["mathema.derive_lines"] = sorted(derive_lines)
        proven = Probe(cj.name, statement, "proven",
                       sketch=proof.sketch, note=note,
                       condition=proof.quantifier, route=route,
                       meta=meta)
        # a sweep of a finite set ran each named missing value too; what
        # the function gave back there is judged as on every route
        listed = _listed_sentinels_fail(ctx, fn, facts, cj_domain, bound_funcs,
                                        assumption or [], statement, note)
        proven = _with_listed_sentinels(proven, listed)
        if proven.verdict == "falsified":
            return proven
        # a derive proof is exact arithmetic; the computation is the
        # float companion's claim. A proof by executing every point of a
        # finite set already is the computation, and spawns none, unless
        # a point read exactly holds where its computation fails
        if not route.startswith("derive:brute_force"):
            _spawn_float_companion(ctx, proven, fn, facts, bound_funcs,
                                   assumption or [])
        else:
            _computation_line(ctx, facts, proof.meta)
        return proven
    if proof.status == "disproven":
        # a brute-force disproof names its own mechanism for the same
        # reason the proof does: the witness came from executing the
        # function at a point the domain admits, not from a symbolic
        # residual that still needs reproducing.
        dis_route = ("derive:brute_force"
                     if proof.meta.get("mathema.derive_route") == "brute_force"
                     else "derive")
        unrun = proof.meta.get("mathema.not_reproduced")
        falsified = Probe(cj.name, statement, "falsified", route=dis_route,
                          sketch=proof.sketch,
                          counterexample=proof.counterexample,
                          note=(f"{note}; uncorroborated: {unrun}".lstrip("; ")  # :draft
                                if unrun else note),
                          meta=_provenance_meta(proof))
        # a symbolic decider can be wrong, only trust the disproof
        # once it reproduces against the REAL function
        gated = _receiver_witness_held(
            _corroboration_gate(falsified, proof, cj, fn, facts,
                                {**cj_domain, **ctx.receiver}, bound_funcs,
                                assum=assumption or []), proof, fn)
        if gated.verdict == "falsified" and ctx.exclude_own_guards \
                and _refused_by_own_guard(fn, proof.witness
                                          or _point_of(gated.counterexample)):
            # the witness is a point f's own guard refuses, outside the
            # working domain of a claim that binds none: no counterexample
            gated = Probe(cj.name, statement, "unknown", route=None,
                          sketch=proof.sketch,
                          note=f"{note + '; ' if note else ''}the derive "
                               f"witness is refused by f's own guard, "
                               f"outside the working domain",
                          meta=_provenance_meta(proof))
        if gated.verdict != "unknown":
            return gated
        # uncorroborated, so the symbolic disproof is not to be trusted
        # and there is no reliable verdict here at all. Over a finite
        # domain there is a better answer available than "unknown":
        # visiting every point settles the claim from the function
        # itself, which is exactly the evidence the failed corroboration
        # went looking for. A sweep that agrees the claim is false
        # supplies the witness the gate could not find; one that proves
        # it confirms the symbolic disproof was the engine bug the gate
        # suspected.
        swept = _brute_force_fallback()
        beyond = _beyond_precision_row(cj, statement, note, swept)
        if beyond is not None:
            _computation_line(ctx, facts, swept.meta)
            return beyond
        if swept is not None:
            if swept.status == "proven":
                mechanism = swept.meta.get("mathema.derive_route",
                                           "brute_force")
                capped = mechanism.endswith(":within_float64")
                _computation_line(ctx, facts, swept.meta)
                proven = Probe(cj.name, statement, "proven",
                               sketch=swept.sketch,
                               note=(f"{note}; {swept.sketch}".lstrip("; ")
                                     if capped else note),
                               condition=swept.quantifier,
                               route=f"derive:{mechanism}",
                               meta=_provenance_meta(swept))
                return proven
            if swept.status == "disproven":
                return Probe(cj.name, statement, "falsified",
                             route="derive:brute_force", sketch=swept.sketch,
                             counterexample=swept.counterexample, note=note,
                             meta=_provenance_meta(swept))
            if swept.meta.get("mathema.sweep_holds"):
                # the disproof nothing reproduced stays flagged on the
                # sweep that holds
                flagged = {k: v for k, v in (gated.meta or {}).items()
                           if k.startswith("mathema.corroboration")}
                return Probe(cj.name, statement, "holds",
                             route="derive:brute_force", sketch=swept.sketch,
                             note=f"{gated.note + '; ' if gated.note else ''}"
                                  f"{swept.sketch}",
                             meta={**_provenance_meta(swept), **flagged})
        # an unknown is superseded by real empirical evidence like any
        # other on route "best": stash the flagged report and fall
        # through to the probe stage (route "derive" reports the stash);
        # the uncorroborated meta rides on the stash so the engine-bug
        # signal survives whichever route wins
        ctx.derive_undecided = gated
        return None
    # undecided/unliftable. `proof.status`
    # (one of "undecided"/"unliftable") is also tagged in
    # `meta`, structured rather than only free text,
    # "genuinely unliftable" and "liftable but undecided"
    # are different failure modes a caller measuring
    # derive-route coverage needs to tell apart
    # programmatically, not just by parsing
    # `.note`/`.sketch`, same precedent as
    # `mathema.foreign_grammar` above, for the identical
    # kind of "verdict is the same on the surface, caller
    # may want the real reason" case.
    skip_meta = {"mathema.derive_status": proof.status}
    if "mathema.timeout" in proof.meta:
        # distinguishes a real wall-clock cutoff from an
        # ordinary "sympy gave up on its own" undecided,
        # both look identical on the surface (same verdict,
        # same proof.status), but a caller measuring derive-
        # route coverage needs to tell them apart the same
        # way it already tells unliftable from undecided.
        skip_meta["mathema.timeout"] = proof.meta["mathema.timeout"]
    # genuinely undecided/unliftable: the claim's own verdict is
    # "unknown" (its epistemic state never moved). Stash the report:
    # on route "best" empirical evidence from the probe stage
    # supersedes it, on route "derive" it is the claim's row
    # (`_derive_alone`). Meta says which kind of couldn't-decide this
    # was.
    ctx.derive_undecided = Probe(
        cj.name, statement, "unknown", route="derive",
        sketch=proof.sketch,
        note=note + "; derive could not decide it",
        meta=skip_meta)
    ctx.derive_intermediates = getattr(proof, "intermediates", None)
    return None


def _recursion_depth_witness(ctx: "_ClaimContext", fn, facts, bound_funcs,
                             assumption, proof, note) -> "Probe | None":
    """Intent:
        The falsification behind a stack-depth refusal: the claim run at
        the top of the recursed parameter's domain, where the refusal
        says the call needs more frames than the interpreter allows. A
        RecursionError there is a raise inside the domain, so the value
        claim is falsified with that executed point as its witness, and
        the refusal's sketch (which names the safe bound) is kept.

        None when there is no finite top, the top is not admitted, the
        run does not end in a RecursionError, or it outruns the fast
        wall-clock cap.

    Notes:
        One point is run, never a sweep: a recursion descends one frame
        per index step before doing any other work, so a call past the
        limit raises after about a thousand frames, while the points
        below the limit can be arbitrarily expensive (a doubly recursive
        definition is exponential in its argument).
    """
    from ._timeout import FAST_TIMEOUT_SECONDS, _WallClockExpired, _with_timeout
    from .gates import _fmt_point, _point_evaluator
    info = proof.meta["mathema.recursion_depth"]
    param, top = info["param"], info["top"]
    if top is None:
        return None
    raised: list = []

    def _recording(*a, **kw):
        try:
            return _exits.call(fn, *a, **kw)
        except Exception as exc:
            raised.append(exc)
            raise

    kit = _point_evaluator(ctx.cj, _recording, facts, ctx.cj_domain,
                           bound_funcs, assumption)
    if kit is None or list(kit["names"]) != [param]:
        return None
    point = {param: top}
    if not kit["admits"](point):
        return None
    try:
        verdict = _with_timeout(lambda: kit["evaluate"](point),
                                FAST_TIMEOUT_SECONDS)
    except (TimeoutError, _WallClockExpired):
        return None
    if verdict is not False or not raised \
            or not isinstance(raised[-1], RecursionError):
        return None
    where = _fmt_point(point, [param])
    cj = ctx.cj
    return Probe(cj.name, ctx.statement, "falsified", route="derive",
                 sketch=proof.sketch,
                 counterexample=f"{where}: raised RecursionError",
                 note=note,
                 stratum=_machine_failure_stratum(raised[-1], where),
                 meta={"mathema.corroboration": "reproduced",
                       "mathema.recursion_depth": dict(info)})


def _lifted_miss_unexecuted(ctx: "_ClaimContext", fn, facts,
                            lifted: "Probe") -> "str | None":
    """Intent:
        Whether a miss the sampling of derive's reconstructed formula
        found (`probe:lifted_numeric`) is a witness: None when the code,
        run exactly at its point, fails the claim; otherwise the sentence
        saying why the point is no witness (the claim has forms the code
        cannot evaluate, the point cannot be read back, or the code run
        there does not fail the relation exactly).
    """
    from ._exact_body import exact_callee
    from .runtime_types import calling
    cj = ctx.cj
    where = f"derive's reconstruction misses the claim at {lifted.counterexample}"
    point = _point_of(lifted.counterexample)
    if not point:
        return f"{where}, a point that cannot be read back, so it is no witness"
    names = set(facts.params)
    try:
        code_l, _aux_l = _validate(cj.lhs, names, ctx.extra)
        code_r, _aux_r = _validate(cj.rhs, names, ctx.extra)
    except InvalidConjecture:
        return (f"{where}, but the code cannot evaluate the claim there (its "
                f"forms are read only by the reconstruction), so that point "
                f"is no witness")
    try:
        env = {name: float(value) for name, value in point.items()}
    except ValueError:
        return f"{where}, a point that cannot be read back, so it is no witness"
    bound = {name: exact_callee(v) for name, v in _bound_funcs_of(cj).items()}
    exact = _exact_verdict(cj, code_l, code_r, env,
                           calling(exact_callee(fn), facts), bound)
    if exact is False:
        return None
    return (f"{where}, but the code run there "
            f"{'satisfies it exactly' if exact else 'has no exact reading of it'}"
            f", so that point is no witness")


def _derive_alone(ctx: "_ClaimContext", probed: "Probe",
                  not_a_witness: "str | None" = None) -> "Probe":
    """Intent:
        The row of a route="derive" claim neither derive nor the probe's
        falsifier settled: unknown on the derive route, the derive
        attempt's own report when one was kept (`ctx.derive_undecided`),
        its reason in the note, then what the probe found: how many
        draws found no counterexample (a sampled pass is no verdict on
        this route), or why it could not run them, or, for a miss of
        derive's reconstruction, why that point is no witness
        (`not_a_witness`).
        `mathema.routes_attempted` names both attempts.
    """
    cj = ctx.cj
    fallen = ctx.derive_undecided
    if fallen is None:
        fallen = Probe(cj.name, ctx.statement, "unknown", route="derive",
                       note=f"{ctx.note}; derive could not decide it".lstrip("; "),
                       meta={"mathema.derive_status": "undecided"})
    note = fallen.note or ""
    if fallen.sketch and fallen.sketch not in note:
        note = f"{note} ({fallen.sketch})" if note.endswith(
            "derive could not decide it") else f"{note}; {fallen.sketch}"
    finding = (probed.meta or {}).get("mathema.computation_finding")
    if not_a_witness is not None:
        said = not_a_witness
    elif probed.verdict in ("holds", "proven"):
        drawn = probed.n or 0
        said = (f"the probe's {drawn} draw{'s' if drawn != 1 else ''} found "
                f"no counterexample, and on the derive route a sampled pass "
                f"is not a verdict")
        if finding:
            said = f"{said}; {finding}"
    else:
        said = _probe_said(probed)
    fallen.note = f"{note}; {said}".lstrip("; ")
    fallen.meta = {**(fallen.meta or {}),
                   "mathema.routes_attempted":
                       f"routes attempted, {_derive_attempt_label(fallen)}; "
                       f"{_probe_attempt_label(probed)}"}
    if finding and probed.verdict in ("holds", "proven"):
        fallen.meta["mathema.computation_finding"] = finding
    return fallen


def _unresolved_bound_names(cj, family=None) -> list:
    """Intent:
        The names a claim binds (by `funcs=` or by a call it makes) that
        resolve to no function, sorted, leaving out the names `family`,
        the family that takes the claim, supplies
        (`families.supplied_names`).
    """
    supplied = families.supplied_names(family)
    return sorted(n for n, v in _bound_callables(cj).items()
                  if v is None and n not in supplied)


def _called_names(cj) -> set:
    """Intent:
        The plain names the claim's statement calls, as `g` in `g(1)`.
    """
    found: set = set()
    for src in (cj.lhs, cj.rhs):
        if not src:
            continue
        try:
            tree = ast.parse(str(src), mode="eval")
        except SyntaxError:
            continue
        found |= {n.func.id for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return found


def _diagnostic(title: str, name: "str | None", key: str, statement: str,
                explanation: str, location: "dict | None" = None) -> str:
    """Intent:
        A diagnostic as plain text: `Error: <title>`, the claim and
        where it is, then one explanation with its fix. The claim is
        `claim <name> of <key>` (`key` the dotted function under test),
        or `claim <statement>` when it has no authored `name`. A known
        `location`, `{"file", "line", "text"}`, makes that line
        `on <file> line <n>, claim ...:` and quotes the source line.
    """
    who = f"claim {name} of {key}" if name else f"claim {statement}"
    lines = [f"Error: {title}", ""]
    if location is None:
        lines.append(f"  {who}")
    else:
        lines.append(f"  on {location['file']} line {location['line']}, "
                     f"{who}:")
        lines.append(f"  {location['line']}:   {location['text']}")
    lines += ["", explanation]
    return "\n".join(lines)


def _names_in_words(names: list) -> str:
    """Intent:
        `names` as `a`, `a and b` or `a, b and c`.
    """
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


#: what `_bound_value` gives for a path that names nothing, a function
#: or a module
_NO_VALUE = object()


def _bound_value(ref: str):
    """Intent:
        The module value a dotted `ref` names when it names one that is
        not a function (`pkg.mod.RULES`, a tuple; None itself; a class
        method as the class holds it), else `_NO_VALUE`.
    """
    from .targets import _import_module
    parts = ref.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj: object = _import_module(".".join(parts[:cut]), ".")
        except Exception:
            continue
        for attr in parts[cut:]:
            obj = inspect.getattr_static(obj, attr, _NO_VALUE)
            if obj is _NO_VALUE:
                return _NO_VALUE
        if callable(obj) or inspect.ismodule(obj):
            return _NO_VALUE
        return obj
    return _NO_VALUE


def _bound_value_words(ref: str) -> "str | None":
    """Intent:
        What a binding's `ref` names when it is a module value and not a
        function (`pkg.mod.RULES, a tuple value, not a function`;
        `pkg.mod.NONE, which is None, not a function`;
        `pkg.mod.Cls.make, a class method, not a plain function`), else
        None.
    """
    value = _bound_value(ref)
    if value is _NO_VALUE:
        return None
    if value is None:
        return f"{ref}, which is None, not a function"  # :draft
    if isinstance(value, classmethod):
        return f"{ref}, a class method, not a plain function"  # :draft
    if isinstance(value, property):
        return f"{ref}, a property, not a function"  # :draft
    return f"{ref}, a {type(value).__name__} value, not a function"  # :draft


def _binding_failure(name: str, ref: str, called: bool,
                     used: bool = False) -> str:
    """Intent:
        The sentence saying why the explicit binding `name = ref` named
        no function, with its fix. `called` is whether the statement
        calls `name`, `used` whether it names it at all.
    """
    import importlib
    value = _bound_value_words(ref)
    if value is not None:
        if not (called or used):
            fix = (f"Fix the path, or remove the binding (the statement "
                   f"does not use {name}).")
        elif isinstance(_bound_value(ref), classmethod):
            fix = ("A binding names a plain function or a static method: "
                   "bind one that calls the class method.")  # :draft
        else:
            fix = ("A binding names a function: write the value into the "
                   "claim, or bind a function that gives it.")  # :draft
        return f"{name} is bound to {value}. {fix}"
    module, _, attr = ref.rpartition(".")
    try:
        importlib.import_module(module or ref)
        why = f"{module} has no attribute {attr}"
    except Exception:
        why = f"the module {module or ref} does not import"
    fix = ("Fix the path." if called else
           f"Fix the path, or remove the binding (the statement does "
           f"not use {name}).")
    return f"{name} is bound to {ref}, and {why}. {fix}"


def _unresolved_bound_message(cj, fn, unresolved: list) -> str:
    """Intent:
        The note for a claim whose bound or called function names
        resolve to nothing: a one-line summary naming the problem (the clause a
        summary row keeps, where the row already names the claim), then a diagnostic block naming the claim, the
        function under test, and one explanation with the fix.
    """
    module = getattr(fn, "__module__", None) or "the function's module"
    key = f"{module}.{getattr(fn, '__qualname__', '')}".rstrip(".")
    statement = f"{cj.lhs} {cj.relation} {cj.rhs}".strip()
    generated = cj.name == auto_claim_name(statement.replace("==", "="))
    called = _called_names(cj)
    explicit = {n: (cj.funcs or {}).get(n) for n in unresolved
                if isinstance((cj.funcs or {}).get(n), str)
                and (cj.funcs or {}).get(n) != n}
    undefined = [n for n in unresolved if n not in explicit]
    name = None if generated else cj.name
    sentences, short = [], []
    if undefined:
        many = len(undefined) > 1
        names = _names_in_words(undefined)
        binds = (", ".join(f'"{n}": "..."' for n in undefined) if many
                 else f'"{undefined[0]}": "pkg.mod.{undefined[0]}"')
        sentences.append(
            f"{names} {'are' if many else 'is'} not defined in module "
            f"{module}. Define {'them' if many else 'it'} there, or bind "
            f"{'them' if many else 'it'}:" + (" " if many else "\n")
            + f"funcs={{{binds}}}")
        short.append(f"{names} {'are' if many else 'is'} not defined")
    used = _names_in_claim(cj)
    for n, ref in explicit.items():
        sentences.append(_binding_failure(n, ref, n in called, n in used))
        value = _bound_value_words(ref)
        short.append(f"{n} is bound to {value}" if value is not None
                     else f"{n} is bound to {ref}, which does not resolve")
    if explicit:
        title = "claim has a binding that does not resolve"
    else:
        title = ("claim calls undefined functions" if len(undefined) > 1
                 else "claim calls an undefined function")
    one = f"{'; '.join(short)}."
    return f"{one} \n" + _diagnostic(title, name, key, statement,
                                     "\n".join(sentences))


def _unresolved_bound_note(cj, fn, unresolved: list, prior: str) -> str:
    """Intent:
        The note for an unresolved-name refusal; `prior`, what the
        claim's note already said, is not repeated.
    """
    return _unresolved_bound_message(cj, fn, unresolved)


def _unresolved_bound_probe(ctx: "_ClaimContext", fn, unresolved: list) -> "Probe":
    """Intent:
        The refusal for a claim calling or binding names that resolve
        to nothing: `skipped:misspecified`, with the invalid-conjecture
        reason code, whatever form the claim takes.
    """
    cj = ctx.cj
    route = cj.route if cj.route == "derive" else None
    return Probe(cj.name, ctx.statement, "skipped:misspecified", route=route,
                 note=_unresolved_bound_note(cj, fn, unresolved, ctx.note),
                 meta={"mathema.invalid_conjecture": True})


def _ground_proof_of(ctx: "_ClaimContext", fn, facts):
    """Intent:
        `_brute_force.ground_proof` for this claim under the extensive
        wall-clock cap: the claim evaluated once at its own literal
        calls, or None when it is not ground, cannot be decided there,
        or outruns the cap.
    """
    from ._brute_force import ground_proof
    from ._timeout import EXTENSIVE_TIMEOUT_SECONDS, _with_timeout
    try:
        return _with_timeout(
            lambda: ground_proof(ctx.cj, fn, facts, _bound_funcs_of(ctx.cj)),
            EXTENSIVE_TIMEOUT_SECONDS)
    except TimeoutError:
        return None


def _ground_probe(ctx: "_ClaimContext", proof, route: str,
                  facts=None) -> "Probe":
    """Intent:
        The record of a ground claim decided at its own call. On the
        probe route: `falsified` with the call as the witness, else
        `holds`. On a derive route the mechanism is the one-point sweep,
        `derive:brute_force`: `falsified` with the call as an executed
        witness, `proven` when the function is shown pure and the call
        has an exact value or meets the relation within its tolerance
        in float64 (the latter on `derive:brute_force:within_float64`),
        `unknown` when the call has no exact value and misses the
        relation beyond float64's precision there, else `holds`.
    """
    from ._brute_force import BEYOND_PRECISION
    cj, note = ctx.cj, ctx.note
    said = "evaluated once, at the claim's own call"
    note = f"{note}; {said}".lstrip("; ")
    meta = {k: v for k, v in _provenance_meta(proof).items()
            if route != "probe" or k != "mathema.derive_route"}
    from ._brute_force import FLOAT_FAILURE
    failed = (proof.meta or {}).get(FLOAT_FAILURE)
    if route == "probe" and failed:
        # on the probe route the float run is the result: the call
        # failed its relation in float64
        return Probe(cj.name, ctx.statement, "falsified", route="probe",
                     counterexample=failed, note=note, meta=meta)
    if proof.status == "disproven":
        unrun = (proof.meta or {}).get("mathema.not_reproduced")
        if route != "probe" and not unrun:
            meta["mathema.corroboration"] = "reproduced"
        if unrun:
            note = f"{note}; uncorroborated: {unrun}"  # :draft
        return Probe(cj.name, ctx.statement, "falsified",
                     route="probe" if route == "probe" else "derive:brute_force",
                     sketch=None if route == "probe" else proof.sketch,
                     counterexample=proof.counterexample, note=note,
                     meta=meta)
    mechanism = proof.meta.get("mathema.derive_route", "brute_force")
    if proof.meta.get(BEYOND_PRECISION) is not None:
        # the call has no exact value and its float64 computation misses
        # the relation beyond float64's precision: no evidence either way
        return Probe(cj.name, ctx.statement, "unknown",
                     route="probe" if route == "probe" else "derive:brute_force",
                     sketch=None if route == "probe" else proof.sketch,
                     note=f"{note}; {proof.sketch}", meta=meta)
    verdict = ("proven" if proof.status == "proven" and route != "probe"
               else "holds")
    note = f"{note}; {proof.sketch}"
    if route != "probe" and facts is not None:
        _computation_line(ctx, facts, proof.meta)
    passed = proof.meta.get("mathema.ground_pass_gap")
    if route == "probe" and passed is not None:
        # the call is the computation line: the gap its pass fell within
        note = f"{note}; " + passed_within_words(
            cj.relation, passed[0], None, passed[1], cj.tolerance)
    fallen = ctx.derive_undecided
    if fallen is not None and route != "probe":
        # the symbolic attempt that did not decide it, in the trail
        trail = _derive_attempt_label(fallen)
        note = f"{note}; symbolic {trail}"
        meta["mathema.routes_attempted"] = (
            f"routes attempted, {trail}; derive:brute_force: {verdict}")
        meta.update({k: v for k, v in (fallen.meta or {}).items()
                     if k.startswith("mathema.derive_") or k == "mathema.timeout"})
        meta["mathema.derive_route"] = proof.meta.get("mathema.derive_route",
                                                      "brute_force")
    return Probe(cj.name, ctx.statement, verdict,
                 route="probe" if route == "probe" else f"derive:{mechanism}",
                 sketch=None if route == "probe" else proof.sketch,
                 note=note, meta=meta)


def _adjudicate_equivalence(ctx: "_ClaimContext", fn,
                            facts) -> "tuple[Probe, Probe | None]":
    """The `f =:= g` ladder, in its own module, as `(claim row,
    computation row)`; see equivalence.py."""
    from .equivalence import adjudicate
    return adjudicate(ctx, fn, facts)


def _lifted_numeric_fallback(ctx, cj, statement, note, cj_domain):
    """Intent:
        Numeric evidence for a claim the probe route cannot evaluate (a
        d()/integrate()/Sum()/lim() law): lambdify the resolved
        symbolic intermediates the stalled derive attempt handed over
        and sample the relation over the declared domain. Route
        `probe:lifted_numeric`, ceiling holds, and the note says
        plainly that what was sampled is mathema's reconstruction, not
        the code.

    Notes:
        Declines (None) without intermediates, under an `assuming`
        clause (the sampler would run off the assumed surface), or for
        a relation the numeric comparison doesn't cover. A
        falsification here carries its executed witness on the
        INTERMEDIATE, real evidence against the claim, whose lift
        provenance the note states.
    """
    if ctx.derive_intermediates is None or ctx.assumption is not None:
        return None
    if cj.relation not in ("==", "~=", "!=", "<=", ">=", "<", ">"):
        return None
    from . import compiled as CF
    from .domain import domain_contains
    lhs_expr, rhs_expr, _params, opaque = ctx.derive_intermediates
    if isinstance(lhs_expr, tuple) or isinstance(rhs_expr, tuple):
        return None
    if opaque is not None:
        free = set(getattr(lhs_expr, "free_symbols", set()))
        if rhs_expr is not None:
            free |= set(getattr(rhs_expr, "free_symbols", set()))
        if any(opaque.is_opaque_symbol(s) for s in free):
            # a non-numeric value (a string, None, an Enum member) has
            # no numeric sampling story; the fallback must decline,
            # not adjudicate nonsense
            return None
    from .records import operational_range
    pinf = operational_range(cj)
    lhs_cf = CF.compile_form(lhs_expr, pseudo_infinity=pinf)
    rhs_cf = CF.compile_form(rhs_expr if rhs_expr is not None else _sympy_zero(),
                             pseudo_infinity=pinf)
    if lhs_cf is None or rhs_cf is None:
        return None

    def admits(point):
        for n, v in point.items():
            bound = cj_domain.get(n)
            if bound is None:
                continue
            try:
                if not domain_contains(float(v), bound):
                    return False
            except Exception:
                return False
        return True

    tol = cj.tolerance if cj.tolerance is not None else DEFAULT_TOLERANCE
    quad = "quad" in (lhs_cf.backend, rhs_cf.backend)
    try:
        if quad:
            # every quad-backed sample is real numeric integration:
            # far fewer trials, and one wall-clock envelope over the
            # whole check so a pathological integrand cannot hang the
            # fallback (expiry = decline, never a verdict)
            from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
            verdict, checked, cx = _with_timeout(
                lambda: CF.numeric_check(lhs_cf, rhs_cf, cj.relation,
                                         cj_domain, tolerance=tol,
                                         admits=admits, trials=12),
                4 * FAST_TIMEOUT_SECONDS)
        else:
            verdict, checked, cx = CF.numeric_check(lhs_cf, rhs_cf,
                                                    cj.relation, cj_domain,
                                                    tolerance=tol,
                                                    admits=admits)
    except TimeoutError:
        return None
    if verdict is None:
        return None
    contract = (f"numeric evidence on derive's own reading of the function "
                f"({checked} samples of that symbolic form, mathema's "
                f"reconstruction, not a run of the code; derive itself "
                f"could not decide it)")
    for cf in (lhs_cf, rhs_cf):
        if cf.validity:
            contract = f"{contract}; {cf.validity}"
            break
    meta = {"mathema.derive_status": "undecided",
            "mathema.lifted_numeric_samples": checked}
    if verdict == "falsified":
        return Probe(cj.name, statement, "falsified",
                     route="probe:lifted_numeric", n=checked,
                     counterexample=cx,
                     note=f"{note}; {contract}", meta=meta)
    return Probe(cj.name, statement, "holds",
                 route="probe:lifted_numeric", n=checked,
                 note=f"{note}; {contract}", meta=meta)


def _sympy_zero():
    import sympy
    return sympy.S.Zero



def _call_arity_mismatch(src: str, fn, param_set: set,
                         pinned: frozenset = frozenset()) -> str | None:
    """Intent:
        The reason a call to `f` in the claim text `src` cannot bind to
        `fn`'s signature (too many or too few arguments, an unknown
        keyword), or None when every such call fits or the signature
        cannot be read.

    Notes:
        A starred argument is not counted and makes the check decline
        for that call. A `pinned` parameter (`let p be ...`) the call
        does not pass itself is passed for it. A parameter literally named `f` makes `f(...)`
        ambiguous, so the check declines entirely.
    """
    if "f" in param_set:
        return None
    try:
        sig = callable_signature(fn)
        tree = ast.parse(src, mode="eval")
    except (TypeError, ValueError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) \
                or any(k.arg is None for k in node.keywords):
            continue
        try:
            given_kw = {k.arg: None for k in node.keywords}
            bound = sig.bind_partial(*([None] * len(node.args)), **given_kw)
            sig.bind(*([None] * len(node.args)), **given_kw,
                     **{p: None for p in pinned
                        if p not in bound.arguments and p in sig.parameters})
        except TypeError as e:
            what = _arity_misfit(sig, len(node.args), list(given_kw),
                                 pinned) or str(e)
            return (f"{what}, so any TypeError is raised by the malformed "
                    f"call itself; call f with its own parameters")
    return None


def _arity_misfit(sig, n_positional: int, keywords: list,
                  pinned: frozenset = frozenset()) -> str | None:
    """Intent:
        What a call with `n_positional` positional arguments and the
        named `keywords` gets wrong against `sig`: too many positional
        arguments (naming the keyword-only parameters they ran into),
        a keyword the signature does not have, one parameter given
        twice, or a required parameter left out. None when none of
        these applies.

    Notes:
        A `pinned` parameter counts as passed, though not toward the
        argument count the text reports. The signature is shown
        as its parameter names, `(a, b, flag)`.
    """
    P = inspect.Parameter
    params = sig.parameters
    shown = f"({', '.join(params)})"
    positional = [n for n, p in params.items()
                  if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]
    kinds = {p.kind for p in params.values()}
    if P.VAR_POSITIONAL not in kinds and n_positional > len(positional):
        kwonly = [n for n, p in params.items() if p.kind is P.KEYWORD_ONLY]
        tail = (f"; {', '.join(kwonly)} "
                f"{'is' if len(kwonly) == 1 else 'are'} keyword-only, "
                f"passed as {kwonly[0]}=..." if kwonly else "")
        return (f"f is called here with {n_positional} positional "
                f"argument(s), but its signature {shown} takes at most "
                f"{len(positional)} by position{tail}")
    for k in keywords:
        if k not in params and P.VAR_KEYWORD not in kinds:
            return (f"f is called here with keyword {k}, which its "
                    f"signature {shown} does not have")
        if k in params and params[k].kind is P.POSITIONAL_ONLY:
            return (f"f is called here with keyword {k}, which its "
                    f"signature {shown} takes only by position")
    by_position = set(positional[:n_positional])
    for k in keywords:
        if k in by_position:
            return (f"f is called here with {k} both by position and by "
                    f"keyword")
    covered = by_position | set(keywords) | set(pinned)
    missing = [n for n, p in params.items()
               if p.default is P.empty
               and p.kind not in (P.VAR_POSITIONAL, P.VAR_KEYWORD)
               and n not in covered]
    if missing:
        required = [n for n, p in params.items()
                    if p.default is P.empty
                    and p.kind not in (P.VAR_POSITIONAL, P.VAR_KEYWORD)]
        return (f"f is called here with {n_positional + len(keywords)} "
                f"argument(s), but its signature {shown} requires "
                f"{len(required)}: {', '.join(missing)} "
                f"{'is' if len(missing) == 1 else 'are'} missing")
    return None


def _int_annotated_params(callee) -> list:
    """Intent:
        The names of a callable's int-annotated parameters, the
        signature's own statement of an integer contract, read for the
        TypeError-misspecification check above. Empty for anything
        unreadable.
    """
    try:
        sig = callable_signature(callee)
    except (TypeError, ValueError):
        return []
    out = []
    for name, prm in sig.parameters.items():
        ann = prm.annotation
        if ann is int or (isinstance(ann, str) and ann.strip() == "int"):
            out.append(name)
    return out


# which machine-failure raise maps to which implementation cause; a
# raise outside this table (ValueError, TypeError, ...) is the contract
# or the mathematics talking and gets no stratum at all
_MACHINE_FAILURE_CAUSES = {
    OverflowError: "implementation:overflow",
    RecursionError: "implementation:recursion-depth",
    MemoryError: "implementation:memory",
}


def _machine_failure_stratum(exc, witness: str) -> dict | None:
    """Intent:
        The stratum for a falsifying in-domain raise, when the raised
        type signals the MACHINE failing (overflow, recursion depth,
        memory), else None.

    Notes:
        `mathematics` is deliberately absent: a machine failure alone
        says nothing about whether the mathematical claim holds, only
        that the number representation gave out before the value
        existed. The verdict stays falsified either way; this only
        classifies.
    """
    for exc_type, cause in _MACHINE_FAILURE_CAUSES.items():
        if isinstance(exc, exc_type):
            return {"blame": "implementation", "cause": cause,
                    "representation": "f64", "witness": witness}
    return None


def _exactly_raises_at(fn, facts, args, kwargs) -> "bool | None":
    """Intent:
        Whether f, read in exact arithmetic, has no value at the point it
        was called with (`args`, `kwargs`, its float arguments read as
        the exact rationals they hold): True when one of its raise
        regions (`_definedness_guards`, the implicit ones such as a zero
        divisor and its explicit raise branches) holds there, False when
        the region list is complete and every region is decided false
        there, None when it cannot be read (a region that does not lift
        or does not settle, a non-numeric argument, the fast wall-clock
        cap).
    """
    import inspect
    from fractions import Fraction

    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    try:
        bound = inspect.signature(fn).bind(*args, **(kwargs or {}))
    except (TypeError, ValueError):
        return None
    point: dict = {}
    for name, value in bound.arguments.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or value != value or value in (float("inf"), float("-inf")):
            return None
        point[name] = sympy.Rational(Fraction(value))

    def decided(cond) -> "bool | None":
        if cond is sympy.true or cond is sympy.false:
            return bool(cond)
        if isinstance(cond, sympy.Not):
            inner = decided(cond.args[0])
            return None if inner is None else not inner
        if isinstance(cond, (sympy.And, sympy.Or)):
            parts = [decided(a) for a in cond.args]
            stop = isinstance(cond, sympy.Or)
            if stop in parts:
                return stop
            return None if None in parts else not stop
        if isinstance(cond, sympy.core.relational.Relational):
            settled = cond.func(sympy.simplify(cond.lhs - cond.rhs), 0)
            if settled is sympy.true or settled is sympy.false:
                return bool(settled)
        return None

    def read() -> "bool | None":
        guards, gaps = _definedness_guards(fn, facts)
        complete = not gaps
        for cond, _exc in guards:
            subs = {s: point[s.name] for s in cond.free_symbols
                    if s.name in point}
            if len(subs) != len(cond.free_symbols):
                complete = False
                continue
            holds = decided(cond.subs(subs))
            if holds is True:
                return True
            if holds is None:
                complete = False
        return False if complete else None

    try:
        return _with_timeout(read, FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    except Exception:
        return None


def _adjudicate_probe(ctx: "_ClaimContext", fn, facts, kinds: dict,
                      sampling) -> "Probe":
    """Intent:
        The probe stage, run under the pinned floating-point regime
        (`probing._pinned_float_env`), so an invalid operation is a
        NaN whatever `numpy.seterr` state the caller carries and the
        verdict and witness are the same in every process.
    """
    from .probing import _pinned_float_env
    kinds = _kinds_as_bound(fn, kinds, ctx.cj_domain,
                            _stated_sequences(fn, facts))
    with _pinned_float_env():
        return _probe_stage(ctx, fn, facts, kinds, sampling)


def _kinds_as_bound(fn, kinds: dict, cj_domain: dict,
                    stated: frozenset = frozenset()) -> dict:
    """Intent:
        The kinds the probe draws with: a parameter the body could read
        as a sequence, but which is not stated to be one (`stated`, from
        `_stated_sequences`) and which the claim binds to a scalar real
        domain (`q in [0, 1]`, no `^n`), is drawn as the scalar the
        claim states.
    """
    out = dict(kinds)
    for p, kind in kinds.items():
        bound = (cj_domain or {}).get(p)
        if kind not in SEQUENCE_KINDS or bound is None or p in stated:
            continue
        if getattr(bound, "dims", ()) or getattr(bound, "base_type", "R") not in ("R", "Z", "N"):
            continue
        scalar = (isinstance(bound, tuple) and not isinstance(bound, frozenset)
                  and len(bound) == 2) or isinstance(bound, Domain)
        if scalar:
            out[p] = "int" if getattr(bound, "base_type", "R") in ("Z", "N") else "scalar"
    return out


def _family_premise_guard(ctx: "_ClaimContext", fn, facts, kinds: dict,
                          cj_domain: dict):
    """Intent:
        The claim's premises as a claim family's own trials apply them
        (`_premises.PremiseGuard`), evaluated in the namespace the
        generic sampling loop uses: the claim vocabulary, the bound
        functions, the parameters (as arrays where the claim reads them
        as vectors or matrices) and the marker dimensions. None when
        the claim has no premise.

    Raises:
        InvalidConjecture: a premise conjunct is not an expression the
            probe evaluates.
        KeyError: a premise conjunct is not a comparison.
    """
    if ctx.assumption is None:
        return None
    from . import _linalg_eval
    from . import _premises
    from . import dimensions as _dims
    from .matrices import _numpy
    from .types import shapes_from_signature
    cj = ctx.cj
    compiled = _premises.compile_premises(cj, ctx.assumption, kinds, ctx.extra)
    try:
        bound = {name: (v if callable(v) else _resolve_bound_ref(v))
                 for name, v in cj.funcs.items()}
    except AttributeError:
        bound = {}
    bound = {name: v for name, v in bound.items() if v is not None}
    array_params = frozenset(
        p for p in _claim_array_ranks(cj_domain, fn, facts)
        if p in kinds) if _numpy() is not None else frozenset()
    if array_params:
        bound = {name: _bound_for_arrays(v) for name, v in bound.items()}
    try:
        resolver = _dims.resolve(facts, shapes_from_signature(fn),
                                 claim_domain=cj_domain)
        bind_env = resolver.bind_env
    except _dims.DimensionConflict:
        bind_env = None
    from .runtime_types import calling
    inner = calling(fn, facts, _declared_elements(cj_domain))
    if array_params:
        inner = _linalg_eval.law_callable(inner)
    base = {"f": inner, F_CALL: inner, **_SAFE_FUNCS, **_linalg_eval.FUNCTIONS,
            **MATH_CONSTANTS, **bound}
    from .claim_families import _OUTSIDE_DOMAIN_FAMILIES
    ignore = (frozenset({cj.lhs.strip()})
              if families.claim_base_name(cj.name) in _OUTSIDE_DOMAIN_FAMILIES
              else frozenset())
    return _premises.PremiseGuard(
        compiled=compiled, params=tuple(facts.params), domain=cj_domain,
        draws=_premises.premise_draws(ctx.assumption, kinds, cj_domain,
                                      tolerance=cj.tolerance),
        solved=_premises.solve_equality(ctx.assumption, kinds, cj_domain),
        base_env=base, array_params=array_params, bind_env=bind_env,
        ignore=ignore)


#: the kind a parameter whose kind is unknown is drawn as, by the shape
#: its evidence establishes; a number keeps the scalar draw
_KIND_OF_SHAPE = {"string": "string", "sequence": "sequence",
                  "mapping": "dict", "bool": "bool"}


def _shape_gate(ctx: "_ClaimContext", fn, facts, kinds: dict,
                bundles: dict) -> "tuple[Probe | None, dict]":
    """Intent:
        The shape evidence for each parameter the claim passes whole to
        f and leaves for the probe to draw (no domain binds it, no
        literal or default holds it): `(row, kinds)`, `row` the unknown
        outcome when one of them has disagreeing evidence nothing
        settles, else None with `kinds` updated to the shape the
        evidence establishes for a parameter whose kind was unknown. A
        parameter with no evidence, or only a string use and no strings
        to draw, keeps its kind and is recorded as an assumed float
        (`ctx.assumed_float`). The parameters whose shape rests on the
        code are kept on `ctx.drawn_shapes`.
    """
    from ._shape_evidence import (assumed_shape, element_shape_missing,
                                  kind_shape, not_established_text,
                                  parameter_shapes)
    cj = ctx.cj
    params = list(facts.params)
    # a call by the function's own name is the same call as `f(...)`
    own = _own_names(cj, fn) & frozenset(ctx.extra or ())
    sides = [_spelled_as_f(t, own)
             for t in (cj.lhs, cj.rhs,
                       *[part for link in (cj.links or ())
                         for part in (link[0], link[2])]) if t]
    varied: set = set()
    variables = _claim_variables(cj, facts)
    held = set(_literal_call_args(_spelled_as_f(cj.lhs, own), params, varied,
                                  variables))
    if cj.rhs:
        held |= set(_literal_call_args(_spelled_as_f(cj.rhs, own), params,
                                       varied, variables))
    held -= varied
    try:
        kept, pins, _problem = call_defaults(fn, cj)
    except Exception:
        kept, pins = {}, {}
    held |= set(kept) | set(pins)
    ctx.shape_held = frozenset(held)
    named = _names_in_claim(cj)
    drawn = [p for p in params
             if p in named and p not in held and p not in bundles
             and p not in ctx.receiver
             and ctx.cj_domain.get(p) is None
             and any(_passed_whole(t, params, p) for t in sides)]
    from ._shape_evidence import Evidence, ParameterShape, generated_ordering
    ordering = generated_ordering(fn)
    if ordering is not None and ordering[0] in bundles and ordering[0] in named:
        ctx.drawn_shapes[ordering[0]] = ParameterShape(ordering[0], Evidence(  # :draft
            "generated dataclass method", "instance",
            f"an instance of {ordering[1].__name__}"))
    if not drawn:
        return None, kinds
    shapes = parameter_shapes(fn, facts, drawn, ctx.cj_domain,
                              written=set(cj.domain or {}))
    out = dict(kinds)
    for p in drawn:
        shape = shapes[p]
        # :draft
        if shape.evidence is None and not shape.disagree \
                and shape.wrapper is None:
            ctx.drawn_shapes[p] = assumed_shape(p)
            if p not in ctx.assumed_float:
                ctx.assumed_float.append(p)
            continue
        # :draft
        if shape.established and shape.evidence is not None \
                and shape.evidence.shape == "string" and not shape.stated \
                and out.get(p) != "string":
            # no string can be drawn without a domain: the use is noted,
            # and the parameter is drawn as an unannotated one is
            ctx.drawn_shapes[p] = assumed_shape(p, string_seen=True)
            ctx.string_seen.append(p)
            if out.get(p) in ("scalar", "unknown", None) \
                    and p not in ctx.assumed_float:
                ctx.assumed_float.append(p)
            continue
        text = (not_established_text(fn, shape) if not shape.established
                else element_shape_missing(fn, shape))
        if text is not None:
            return Probe(cj.name, ctx.statement, "unknown", route=None,
                         note=f"{ctx.note}; {text}".lstrip("; "),
                         meta={"mathema.probe_gap": "shape-not-established",  # :draft
                               "mathema.shape": {p: shape.as_record()}}), kinds
        evidence = shape.evidence
        if evidence is None:
            continue
        if evidence.shape in _KIND_OF_SHAPE \
                and kind_shape(out.get(p)) != evidence.shape:
            out[p] = _KIND_OF_SHAPE[evidence.shape]
        if not shape.stated:
            ctx.drawn_shapes[p] = shape
    return None, out


def _draw_defect(ctx: "_ClaimContext", fn, call_raised: list,
                 call_raised_at: list, exc: BaseException) -> "dict | None":
    """Intent:
        The draw defect `exc` shows, when f itself raised it at an
        operation on the value of a parameter whose shape only the code
        established (`ctx.drawn_shapes`), and f has returned on no earlier
        draw of the claim (`ctx.f_returned`): `{param, raised, line,
        place, quoted, drawn, evidence}`; None otherwise, and when the
        raise
        is explained by a value the claim holds (`ctx.shape_held`), a
        default or a literal, or is an attribute missing from every
        value of the shape firm evidence establishes
        (`attribute_no_shape_has`), or the shape settles a
        disagreement (`ParameterShape.settled`).
    """
    if not ctx.drawn_shapes or call_raised_at[0] is None \
            or ctx.f_returned:  # :draft
        return None
    # f, or the function under test called by its own name
    if call_raised[0] != "f" and call_raised[0] not in (
            _own_names(ctx.cj, fn) & frozenset(ctx.extra or ())):
        return None
    from ._shape_evidence import (attribute_no_shape_has, definition_line_text,
                                  wrong_shape_use)
    from ._signatures import callable_signature
    _callee, args, kwargs = call_raised_at[0]
    try:
        values = dict(callable_signature(fn).bind_partial(*args, **kwargs)
                      .arguments)
    except (TypeError, ValueError):
        return None
    found = wrong_shape_use(fn, values, exc, set(values) - ctx.shape_held)
    if found is None or found[0] not in ctx.drawn_shapes \
            or ctx.drawn_shapes[found[0]].stated \
            or ctx.drawn_shapes[found[0]].settled \
            or attribute_no_shape_has(ctx.drawn_shapes[found[0]], exc):
        return None
    p, line = found
    place, quoted = definition_line_text(fn, line)
    evidence = ctx.drawn_shapes[p].evidence
    return {"param": p, "raised": type(exc).__name__, "line": line,
            "place": place, "quoted": quoted,
            "drawn": type(values[p]).__name__,
            "evidence": evidence.detail if evidence is not None else ""}


def _draw_defect_row(ctx: "_ClaimContext", statement: str, note: str,
                     defect: dict) -> "Probe":
    """Intent:
        The unknown outcome of a probe whose draw had the wrong shape.
    """
    p = defect["param"]
    quoted = f' "{defect["quoted"]}"' if defect["quoted"] else ""
    text = (f"the draw for {p} had the wrong shape ({defect['place']}{quoted}): "  # :draft
            f"f raised {defect['raised']} at an operation on {p}, drawn as "
            f"{defect['drawn']} because {defect['evidence']}; bind {p} in "
            f"the claim (for {p} in ...), or annotate it")
    return Probe(ctx.cj.name, statement, "unknown", route=None,
                 note=f"{note}; {text}".lstrip("; "),
                 meta={"mathema.draw_defect": {  # :draft
                     k: defect[k] for k in ("param", "raised", "line",
                                            "drawn")}})


def _probe_stage(ctx: "_ClaimContext", fn, facts, kinds: dict,
                 sampling) -> "Probe":
    """Intent:
        `_probe_stage_in_slots` under the hole members of f's slot
        types: a value f returns is read against a `{missing}` bound as
        a hole of the runtime its containers are realised in (see
        `_null_is_a_hole`).
    """
    token = _NULL_IS_A_HOLE.set(_null_is_a_hole(facts))
    ctx.sampling_plan = None
    ctx.drawn_shapes = {}
    ctx.assumed_float = []
    ctx.string_seen = []
    ctx.f_returned = False
    try:
        row = _probe_stage_in_slots(ctx, fn, facts, kinds, sampling)
    finally:
        _NULL_IS_A_HOLE.reset(token)
    if ctx.sampling_plan is not None:
        from ._sampling_plan import plan_text, to_json
        replay = _REPLAY.get()
        if replay is not None and replay.found is None:
            replay.found = ctx.sampling_plan
        row.meta = {**(row.meta or {}),
                    "mathema.sampling_plan": to_json(ctx.sampling_plan)}  # :draft
        if row.sketch is None and row.verdict in ("holds", "falsified"):
            # an undecided or skipped probe row's sketch is the reason it
            # gave (`_probe_said`), so only a decided row states the plan
            row.sketch = plan_text(ctx.sampling_plan)
    if ctx.assumed_float or ctx.string_seen:
        from ._shape_evidence import assumed_float_text, string_seen_text
        row.meta = {**(row.meta or {}), "mathema.assumed_shape": {  # :draft
            p: "float" for p in ctx.assumed_float}}
        said = ([assumed_float_text(ctx.assumed_float)] if ctx.assumed_float
                and (row.meta or {}).get("mathema.draw_defect") is None else [])
        said += [string_seen_text(p) for p in ctx.string_seen]
        row.note = "; ".join([*said, row.note or ""]).rstrip("; ")
    if ctx.drawn_shapes and row.verdict in ("holds", "falsified", "proven"):
        row.meta = {**(row.meta or {}), "mathema.drawn_shapes": {  # :draft
            p: shape.as_record() for p, shape in ctx.drawn_shapes.items()}}
    # a negated predicate's probe ran the positive claim
    return _negation_of(row) if ctx.cj.negated else row


def _literals_beyond_float(cj) -> list:
    """Intent:
        The numeric literals a claim's sides write that float64 reads as
        an infinity (`1e400`), each as written; empty when there is none.
    """
    import math
    out: list = []
    for text in (cj.lhs, cj.rhs, *(part for link in (cj.links or ())
                                   for part in (link[0], link[2]))):
        if not text:
            continue
        try:
            tree = ast.parse(str(text), mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float) \
                    and math.isinf(node.value):
                written = ast.get_source_segment(str(text), node) or repr(node.value)
                if written not in out:
                    out.append(written)
    return out


#: whether a `None` that f returns is the null hole of the runtime its
#: containers are realised in, while one claim is probed
_NULL_IS_A_HOLE: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "mathema_null_is_a_hole", default=False)


def _null_is_a_hole(facts) -> bool:
    """Intent:
        Whether some container parameter of f is realised in a runtime
        whose holes include `null` (a pandas or a polars Series): a
        reduction over it answers no value with that runtime's null,
        which Python returns as `None`.
    """
    from .runtime_types import adapter, realised_parameters
    try:
        found = realised_parameters(facts)
    except Exception:
        return False
    for detection in found.values():
        runtime = adapter(detection.adapter)
        if "null" in (getattr(runtime, "MISSING_MEMBERS", ()) or ()):
            return True
    return False


#: the replay `mathema.testing.regenerate` runs a claim's probe under:
#: the probe draws the plan's trials, records each point and never
#: calls the function
_REPLAY: "_ContextVar" = _ContextVar("mathema_replay", default=None)


def _premise_lengths(kinds: dict, resolver, shape_lo, shape_hi) -> dict:
    """Intent:
        The `(lo, hi)` lengths each sequence parameter is drawn at where
        a premise bounds its length (`_shape_constraints`), an unbounded
        top at four times the floor and at least 6, as the size draw
        takes it.
    """
    out: dict = {}
    for p in kinds:
        key = resolver.key(p, 0) if p in resolver.shapes else None
        if key is None or not (key in (shape_lo or {}) or key in (shape_hi or {})):
            continue
        lo = max(1, (shape_lo or {}).get(key, 1))
        out[p] = (lo, max(lo, (shape_hi or {}).get(key, max(6, 4 * lo))))
    return out


def _claim_stream_seed(cj, statement: str) -> int:
    """Intent:
        The seed of a claim's own random stream on the probe route, read
        off the base seed and the claim's canonical text (`_stream.claim_seed`);
        the rendered statement stands in for a claim with no canonical text.
    """
    from ._sampling import _RNG_SEED
    from ._stream import claim_seed
    from .spec import canonical_claim_text
    try:
        text = canonical_claim_text(cj)
    except Exception:
        text = statement
    return claim_seed(_RNG_SEED, text)


def _probe_stage_in_slots(ctx: "_ClaimContext", fn, facts, kinds: dict,
                          sampling) -> "Probe":
    """Intent:
        The probe stage: relation/exception-type gates, a registered
        family's `probe:algorithmic` technique, then the generic
        seeded sampling loop over compiled lhs/rhs, with the final
        holds/falsified/skipped triage. Always returns a Probe.

    Notes:
        `sampling` is the per-call lazy `SamplingSetup` provider,
        shared with `probe()`'s own structural checks, computed at most
        once per `check_conjectures` call.
    """
    cj, statement, note = ctx.cj, ctx.statement, ctx.note
    cj_domain, extra, family = ctx.cj_domain, ctx.extra, ctx.family
    drawn_kinds = _bound_kinds(cj, kinds, list(facts.params),
                               _stated_sequences(fn, facts))
    # the parameters drawn as plain values from their binding
    as_values = {p for p, k in drawn_kinds.items() if k != kinds.get(p)}
    kinds = drawn_kinds
    bundles = _instance_bundles(fn, facts)
    from .domain import unbounded_directions
    from .records import operational_infinity, operational_range
    from .types import shapes_from_signature
    pinf = operational_range(cj)
    # the real parameters no domain was declared for: the generic
    # sampling loop runs them along the whole reach
    shaped = set(shapes_from_signature(fn) or {})
    bare = [p for p, k in kinds.items()
            if k in ("scalar", "unknown") and cj_domain.get(p) is None
            and p not in shaped and p not in bundles]
    if pinf is not None:
        # the resolved pseudo-infinity is the computation's reading of
        # the declared oo: this stage (and only this stage) runs
        # infinite endpoints to it, and the record says so with its
        # source; the derive stage never sees this, so a proof still
        # covers actual infinity (P1, P6)
        cj_domain, _approximated = _operational_domain(cj_domain, pinf,
                                                       vectors=True)
        directions = [p for p, k in kinds.items() if k in _DIRECTION_KINDS]
        directions += sorted(set(cj.free_vars or ()) - set(directions))
        if unbounded_directions(directions, ctx.cj_domain):
            resolved = operational_infinity(cj)
            note = (f"{note}; the computation approximates infinity as "
                    f"{resolved.magnitude():g}; the "
                    f"mathematics keeps the declared oo").lstrip("; ")
    region_claim = region_row_kind(cj.name) is not None
    if not region_claim and cj.relation not in (frozenset({"==", "~=", "!=", "<=", ">=", "<", ">",
                                      "in", "not in", "raises"})
                           | (routes.examine_predicates()
                              & routes.route_capabilities("probe"))):
        # a safety predicate passes only when the capability table says
        # the probe route can evaluate it (today just is_missing_safe,
        # whose empirical half is a literal-NaN call served by its
        # registered probe:algorithmic family below, the generic
        # sampling loop still never sees it; the family guard after the
        # dispatch catches a decline).
        return Probe(cj.name, statement, "skipped", route=None,
                     note=f"unknown relation {cj.relation!r}")
    raised_type = (_resolve_exception_type(cj.rhs, fn)
                   if cj.relation == "raises" and cj.rhs else None)
    if cj.relation == "raises" and cj.rhs and raised_type is None:
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=f"unknown exception type {cj.rhs!r}")
    # A registered family's own "probe:algorithmic" route, tried
    # before the generic blind-sampling loop below, reachable for
    # route="best" once ordinary derive/family-derive didn't resolve
    # the claim, and for a plain route="probe" claim on a
    # family-owned name (the orchestration loop resolves the family
    # for every concrete route). Calls fn directly, not through the
    # compiled lhs/rhs eval() the generic loop below needs.
    # A claim under any name whose statement is a derivative-sign
    # family's (`d(f(x), x) >= 0`) reaches that family's technique, run
    # as the family's own claim (`monotonic_increasing[x]`).
    algo_family, family_cj, by_statement = family, cj, None
    if family is None:
        by_statement = _derivative_family_by_statement(cj, fn, facts)
        if by_statement is not None:
            algo_family = by_statement[0]
            family_cj = _dc_replace(cj, name=by_statement[1])
    algo_route = (families._routes_of(algo_family).get("probe:algorithmic")
                  if algo_family is not None else None)
    if algo_route is not None:
        # the probe is registered under "probe:algorithmic", but a member
        # may name a more specific mechanism to stamp (fuzz + shrink ->
        # "probe:minimal_example"); the stamped subroute has its own rung
        # on EVIDENCE_LADDER.
        probe_route = families._attribute(algo_family, "probe_route",
                                          "probe:algorithmic")
        setup = sampling()
        from . import _premises
        from .runtime_types import calling
        try:
            guard = _family_premise_guard(ctx, fn, facts, kinds, cj_domain)
        except (InvalidConjecture, KeyError) as e:
            return Probe(cj.name, statement, "skipped", route=None,
                         note=f"{note}; assuming clause isn't evaluable "
                              f"on the probe route: {e}")
        family_fn = calling(fn, facts, _declared_elements(cj_domain))
        with _premises.active(guard):
            algo_result = families._guarded(
                algo_route, "route", algo_route,
                guard.wrap(family_fn) if guard is not None else family_fn,
                facts, family_cj, {**cj_domain, **ctx.receiver},
                _Counted(_claim_stream_seed(cj, statement)), setup.budget)
        premise_unmet = (guard is not None and guard.admitted == 0
                         and guard.rejected > 0)
        if algo_result is not None:
            # (verdict, checked, cx), optionally with the established
            # sketch, and then the family's own record meta, copied onto
            # the record, whose `mathema.sampled` text (what was sampled)
            # joins the note
            verdict, checked, cx, established, algo_meta = families._contract(
                algo_route, functools.partial(
                    _family_probe_result,
                    closed=not families._is_core(algo_route),
                    by_core=families._is_core(algo_route),
                    rerun=lambda text: _ran_family_text_witness(
                        family_fn, facts, str(family_cj.lhs or "").strip(),
                        text, cj_domain)), algo_result)
            if guard is not None and guard.unvalued is not None \
                    and verdict != "falsified":
                # a trial the premise had no value at was set aside
                # unrun, so the family's verdict rests on fewer points
                # than the premise admits
                return _premise_unvalued_family_row(
                    cj, statement, note, guard.unvalued, checked)
            if by_statement is not None:
                note = f"{note}; {_how_the_family_checks(by_statement[1])}".lstrip("; ")
            if algo_meta.get("mathema.sampled"):
                note = f"{note}; {algo_meta['mathema.sampled']}".lstrip("; ")
            # a family's caveat (a hidden input, a restore that failed) is
            # a sentence in the row's note, never a key of its own; it
            # rides on the Probe, outside the record, for a function-wide
            # conjunction to carry into its own note
            caveat = algo_meta.pop("mathema.caveat", None)
            if caveat:
                note = f"{note}; {caveat}".lstrip("; ")
            algo_meta = algo_meta or None

            def _with_caveat(row):
                row._caveat = caveat
                return row
            if verdict == "proven":
                # an ESTABLISHED empirical examination: the guard only
                # lets this through with the exhaustive-coverage
                # sketch, so the surety is real however it was reached
                return Probe(cj.name, statement, "proven", n=checked,
                             route=probe_route, sketch=established,
                             note=note, meta=algo_meta)
            if verdict == "falsified":
                # the safety families whose falsification is BY
                # CONSTRUCTION about the implementation stratum:
                # spelling divergence, unguarded crashes, an overflow
                # and a recursion limit have no mathematical reading at
                # all; a roll-up carries the cause its failing child
                # reports (`mathema.cause`)
                family_cause = {
                    "is_representation_safe": "implementation:representation",
                    "is_language_defined":
                        "implementation:accidental-crash",
                    "is_overflow_safe": "implementation:overflow",
                    "is_recursion_safe": "implementation:recursion-depth",
                }.get(families.claim_base_name(cj.name)) or (
                    algo_meta or {}).get("mathema.cause")
                return _with_caveat(Probe(
                    cj.name, statement, "falsified", n=checked,
                    route=probe_route, counterexample=cx, note=note,
                    stratum=({"blame": "implementation",
                              "cause": family_cause,
                              "witness": cx}
                             if family_cause else None),
                    meta=algo_meta))
            if verdict == "holds":
                return _with_caveat(Probe(
                    cj.name, statement, "holds", n=checked,
                    route=probe_route, note=note, meta=algo_meta))
            if verdict == "unknown":
                # the family examined the function and could not
                # settle it (a roll-up with an unsettled child): the
                # honest unknown, with what was examined in the note
                return Probe(cj.name, statement, "unknown", n=checked,
                             route=probe_route,
                             note=note + (f"; {cx}" if cx else ""),
                             meta=algo_meta)
            why = cx or ("no sampled point satisfied the assuming clause"
                         if premise_unmet else "no evaluable inputs")
            return Probe(cj.name, statement, "skipped", route=probe_route,
                         note=note + f"; {why}", meta=algo_meta)
    if region_claim:
        # the executed reading above is the last one, and it could
        # not sample a point of this claim
        return Probe(cj.name, statement, "unknown", route=None,
                     note=f"{note}; {region_row_kind(cj.name)} is decided by "
                          f"running the code, and the probe could not draw "
                          f"a single point of this claim")
    if cj.relation in routes.examine_predicates():
        # only reachable when the registered family declined, the
        # generic sampling loop below has no meaning for a
        # domain-safety predicate, so stop here rather than
        # dispatching predicate text into the compiled-expression
        # machinery.
        return Probe(cj.name, statement, "unknown", route=None,
                     note=f"{note}; the built-in claim {cj.relation} could not "
                          "decide it, and the probe has no other way to "
                          "check it")
    # every parameter the claim passes to f is drawn in the shape its
    # evidence establishes; one whose shape nothing establishes is drawn
    # as a float, as an unannotated parameter is, and one whose evidence
    # disagrees with nothing to settle it is not drawn
    shape_row, kinds = _shape_gate(ctx, fn, facts, kinds, bundles)
    if shape_row is not None:
        return shape_row
    bare = [p for p, k in kinds.items()
            if k in ("scalar", "unknown") and ctx.cj_domain.get(p) is None
            and p not in shaped and p not in bundles]
    # a string parameter with no stated domain has no honest sampling
    # story, as in the automatic probes: numbers drawn for it would
    # falsify the claim on inputs the function was never meant to take
    from .domain import bare_text_type
    named = _names_in_claim(cj)
    for p, k in kinds.items():
        if k == "string" and p in named and (
                ctx.cj_domain.get(p) is None or bare_text_type(ctx.cj_domain.get(p))):
            return Probe(
                cj.name, statement, "skipped", route=None,
                note=(f"{note}; {string_domain_hint(p)}, or annotate it "
                      "Literal[...]"),
                meta={"mathema.probe_gap": "string-domain-missing"})
    # the generic loop's reading of the domain: every unbounded direction,
    # declared or bare, runs with finite values out to the resolved
    # pseudo-infinity, else the number representation's maximum (P1: a
    # real domain contains no infinity)
    from ._sampling import representation_reach
    reach_max = representation_reach()
    cj_domain, _approximated = _operational_domain(
        cj_domain, pinf if pinf is not None else (-reach_max, reach_max),
        bare=bare)
    other_spelling = _derivative_outside_the_family_forms(
        cj, facts, unliftable=ctx.derive_undecided is not None
        and (ctx.derive_undecided.meta or {}).get("mathema.derive_status")
        == "unliftable")
    if other_spelling is not None:
        return Probe(cj.name, statement, "skipped", route=None,
                     note=other_spelling,
                     meta={"mathema.invalid_conjecture": True})
    try:
        if cj.relation == "raises" or cj.rhs_bound is not None:
            code_l, aux_names = _validate(cj.lhs, set(kinds), extra)
            code_r = None
        else:
            code_l, aux_l = _validate(cj.lhs, set(kinds), extra)
            code_r, aux_r = _validate(cj.rhs, set(kinds), extra)
            aux_names = aux_l | aux_r
    except InvalidConjecture as e:
        return Probe(cj.name, statement, "skipped", route=None, note=str(e),
                     meta={"mathema.invalid_conjecture": True})
    aux = sorted(aux_names)
    # a bound extra function is either an already-live callable (an
    # in-process convenience for a caller adjudicating one Conjecture
    # directly, e.g. claim("f(x) == g(x)", funcs={"g": other_fn})) or
    # a dotted "module.qualname" reference, the same shape a spec
    # key already uses, resolved here. Only the reference form
    # survives declare()/entry_claims()'s round trip through the
    # declared-schema dict shape, since a live callable has no
    # serializable representation there.
    try:
        bound_funcs = {name: (v if callable(v) else _resolve_bound_ref(v))
                      for name, v in cj.funcs.items()}
    except AttributeError:
        bound_funcs = {}
    if any(v is None for v in bound_funcs.values()):
        unresolved = [name for name, v in bound_funcs.items() if v is None]
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=_unresolved_bound_note(cj, fn, unresolved, note),
                     meta={"mathema.invalid_conjecture": True})
    from . import _premises
    premise_words = _premises.premise_words()
    assum_eval = None
    if ctx.assumption is not None:
        try:
            assum_eval = _premises.compile_premises(
                cj, ctx.assumption, kinds, extra)
        except (InvalidConjecture, KeyError) as e:
            return Probe(cj.name, statement, "skipped", route=None,
                         note=f"{note}; assuming clause isn't evaluable "
                              f"on the probe route: {e}")
    # an EQUALITY conjunct makes the feasible region a measure-zero
    # surface random draws essentially never land on: solve the
    # equality for one variable symbolically, so every trial computes
    # that coordinate from the others and sits exactly on the surface
    # (the rejection filter below still checks every other conjunct)
    assum_solved = (_premises.solve_equality(ctx.assumption, kinds, cj_domain)
                    if assum_eval is not None else None)
    from . import dimensions as _dims
    from .types import shapes_from_signature
    try:
        resolver = _dims.resolve(facts, shapes_from_signature(fn),
                                 claim_domain=cj_domain)
    except _dims.DimensionConflict as e:
        # the claim's own space form contradicts the signature's Shape
        # marker on how many axes a parameter has: misspecified, skipped
        # with the reason, never adjudicated against one of two shapes
        return Probe(cj.name, statement, "skipped", route=None,
                     note=f"{note}; {e}",
                     meta={"mathema.premise": "dimension-conflict"})
    shape_lo, shape_hi, shape_groups = _shape_constraints(
        ctx.assumption, resolver)
    plan_dims = bool(resolver.distinct_keys())
    premise_draws = _premises.premise_draws(ctx.assumption, kinds,
                                            cj_domain, tolerance=cj.tolerance)
    from .types import structures_from_signature
    # a parameter's structure comes from its signature marker and from
    # an `assuming A is symmetric` premise; both narrow synthesis the
    # same way, the premise's set unioned onto the marker's
    # a parameter the claim binds to numbers is drawn as a number: its
    # marker then says something of that number, and names no matrix
    param_structures = {p: props
                        for p, props in structures_from_signature(fn).items()
                        if not _binds_numbers((cj.domain or {}).get(p))}
    for _pp, _props in (ctx.premise_structures or {}).items():
        param_structures[_pp] = tuple(sorted(
            set(param_structures.get(_pp, ())) | set(_props)))
    # the runtime type each sequence parameter is realised as, and the
    # matrices drawn as nested lists, which stay within the list
    # adapter's size cap per axis
    from .runtime_types import ListAdapter, realised_parameters
    runtime_names = {p: d.adapter
                     for p, d in realised_parameters(facts).items()}
    nested = {p for p in kinds if p not in runtime_names and (
        param_structures.get(p) or (resolver.shapes.get(p) is not None
                                    and resolver.shapes[p].ndim >= 2))}
    if shape_lo is not None and shape_hi is not None:
        for p in nested:
            for axis in range(resolver.shapes[p].ndim
                              if p in resolver.shapes else 1):
                key = resolver.key(p, axis)
                if key is not None:
                    shape_hi[key] = min(
                        shape_hi.get(key, max(8, 4 * shape_lo.get(key, 2))),
                        ListAdapter.SIZE_CAP)
    setup = sampling()
    # the claim's own stream, seeded from its text: its draws are the
    # same whichever claims are checked before it
    from .probing import _SpecialCycle as _Lap
    stream_seed = _claim_stream_seed(cj, statement)
    rng = _Counted(stream_seed)
    specials = _Lap(rng)
    from .probing import claim_sampling_budget
    risk, budget = claim_sampling_budget(
        setup, facts, cj_domain,
        bound={p: cj_domain[p] for p in (cj.domain or {}) if p in cj_domain})
    if getattr(cj, "trials", None) is not None:
        # the claim's own trials, which may exceed the usual limit
        budget = cj.trials
    critical_hints, truncated_hints = setup.critical_hints, setup.truncated_hints
    probe_route = setup.route
    # each parameter's critical-point lap, on the claim's own stream
    extra_cycles = {p: _Lap(rng, values=critical_hints[p])
                    for p in setup.extra_cycles}
    if ctx.wrapped_witness:  # :draft
        # the point derive names on the function a catching wrapper
        # wraps is among the first draws of its parameter
        from .probing import _SpecialCycle as _Cycle
        critical_hints, extra_cycles = dict(critical_hints), dict(extra_cycles)
        for _p, _v in ctx.wrapped_witness.items():
            if _p in facts.params:
                critical_hints[_p] = [_v, *critical_hints.get(_p, [])]
                extra_cycles[_p] = _Cycle(rng, values=critical_hints[_p])
    # whether a draw evaluated this pass sat on an analytically
    # discovered critical point (`SamplingSetup.earned_route`)
    drew_critical = False
    from .probing import _language_lap
    # a language-bound parameter's first draws are one lap over its
    # language's hazards
    language_laps = {p: lap for p in kinds
                     if (lap := _language_lap(rng, cj_domain.get(p))) is not None}
    # a finite set's listed sentinels: each value they stand for is
    # drawn once, before any random draw
    from .types import missing_policy_from_signature
    missing_laps = _missing_laps(rng, kinds, cj_domain, ctx.missing,
                                 record_domain=ctx.record_domain,
                                 signature=missing_policy_from_signature(fn))
    from .probing import _SpecialCycle
    for _p in list(language_laps):
        if _p in missing_laps:
            # the absence a language binding admits comes before its hazards
            lap = language_laps[_p]
            first = missing_laps.pop(_p).first_values() + list(lap._first)
            language_laps[_p] = _SpecialCycle(rng, values=lap._values[len(lap._first):],
                                              first=first)
    # what the record says was tried for each listed sentinel
    missing_meta = ({"mathema.missing": {"tried": {
        p: [repr(v) for v in lap.first_values()]
        for p, lap in missing_laps.items()}}} if missing_laps else {})
    # what the function did at each missing input it was called with
    from .probing import ExecutedMissing, LastCall, with_executed
    executed_record = ExecutedMissing()
    from .probing import signature_defaults
    executed_record.defaults = signature_defaults(fn)
    f_call = LastCall()
    from .probing import parameter_defaults
    f_call.defaults = parameter_defaults(fn)
    from ._missing_words import claim_states_none, declared_optional_return
    declared_return = declared_optional_return(fn)
    # a claim stating None as a side declares the absence, as the return
    # type would
    states_none = claim_states_none(cj)
    # a membership whose right-hand side names a missing value asks
    # about the missing output itself, and is judged at every point
    asks_missing = _asks_missing(cj)
    # each vector, matrix or table parameter meets its floor of
    # degenerate containers first, then random draws carrying holes
    axis_users: dict = {}
    for _p in kinds:
        for _axis in range(resolver.shapes[_p].ndim if _p in resolver.shapes else 0):
            axis_users.setdefault(resolver.key(_p, _axis), set()).add(_p)
    containers = {}
    import random as _random_mod

    from ._sampling import _RNG_SEED
    from .probing import bound_element_type
    from ._shape_evidence import drawn_container
    from .runtime_types import annotated_container, as_annotated, as_element_type
    # the set, frozenset or tuple a sequence parameter's annotation
    # names (else the tuple its default or a use names), and the type of its
    # elements: every draw of it, a recorded witness replayed included,
    # is passed as a member of that type
    containers_of = {_p: made for _p, _k in kinds.items()
                     if _k in SEQUENCE_KINDS
                     and (made := annotated_container(fn, _p)
                          or drawn_container(fn, ctx.drawn_shapes.get(_p)))
                     is not None}

    def as_typed(value, p):
        typed = as_annotated(value, containers_of.get(p))
        if kinds.get(p) not in SEQUENCE_KINDS:
            return typed
        return as_element_type(typed, bound_element_type(sample_bound(p)))
    implied_rng = _random_mod.Random(_RNG_SEED + 1)
    for _p, _k in kinds.items():
        # a length is the floor's to choose only when no other parameter
        # shares its axis and neither the claim nor a binding over a
        # marker's name fixes a number for it
        shared = any(len(users) > 1 or not str(key).isidentifier()
                     or key in resolver.fixed
                     for key, users in axis_users.items()
                     if key is not None and _p in users)
        made = _container_draws(_p, _k, cj_domain.get(_p),
                                (ctx.record_domain or {}).get(_p), ctx.missing or {},
                                resolver, shared, bool(param_structures.get(_p)),
                                {key[len(_p) + 1:]: b for key, b in cj_domain.items()
                                 if key.startswith(_p + ".")
                                 and key[len(_p) + 1:].isidentifier()},
                                reach=pinf,
                                distinct=containers_of.get(_p) in (set, frozenset))
        if made is not None:
            containers[_p] = made

    def completed_at(point_args) -> bool:
        # a missing input the claim's own binding does not list: the
        # parameter's binding, or the binding of the path that reached it.
        # A value the claim's call writes (`f(nan)`) is a point the claim
        # names, judged by it  :draft
        from ._missing_policy import keys_of
        for p, v in zip(kinds, point_args):
            if p in written_by_the_call:
                continue
            for q, _k, _m in keys_of({p: v}, executed_record.paths):
                if not _lists_sentinel(cj_domain.get(q if q in cj_domain else p)):
                    return True
        return False
    lap_floor = None
    # a container's completed domain, its elements' unbounded ends at the
    # resolved pseudo-infinity when one applies
    capped_records = (ctx.record_domain or {}) if pinf is None else \
        _operational_domain(ctx.record_domain or {}, pinf, vectors=True)[0]

    def sample_bound(p):
        # a container's elements are drawn from its completed domain, so
        # every spelling of one claim draws the same points; a scalar's
        # from the binding as written
        if p in containers and p not in ctx.implied:
            return capped_records.get(p) or cj_domain.get(p)
        return cj_domain.get(p)

    longest_lap = max([*(lap.lap_size() for lap in (*language_laps.values(),
                                                     *missing_laps.values())),
                       *(c.remaining() for c in containers.values())],
                      default=0)
    if longest_lap > budget:
        # a lap longer than the complexity budget raises the trial
        # count to the lap, so every hazard is visited, and the
        # sampling line says so
        lap_floor = (longest_lap, budget)
        budget = longest_lap
    # a replay of a recorded plan runs the plan's own trial count
    replay = _REPLAY.get()
    if replay is not None:
        budget = replay.plan.budget
    checked, cx, cx_stratum = 0, None, None
    # the largest exact ordering violation the default allowance
    # absorbed, and the arguments it happened at
    absorbed, absorbed_at, absorbed_allowance = 0.0, None, DEFAULT_TOLERANCE
    # the largest disagreement a draw's own round-off accounted for
    roundoff_absorbed, roundoff_at = 0.0, None
    # the largest equality gap the relative tolerance absorbed at a draw
    # that holds in exact arithmetic, and the draws that passed only
    # within a tolerance and could not be evaluated exactly
    relative_absorbed, relative_at = 0.0, None
    # the largest gap any pass of `==`, `<=` or `>=` fell within, the
    # allowance there and the arguments it happened at
    passed_gap, passed_allowance, passed_at = 0.0, 0.0, None
    inconclusive = 0
    # whether the claim writes a literal with more digits than a double
    # carries, which its float evaluation reads rounded
    # a literal float64 cannot carry (more digits than a double, or past
    # its range, where it reads as an infinity): each draw is decided on
    # the number as written, exactly
    long_literals = bool(overlong_literals(" ".join(
        str(part) for part in (cj.lhs, cj.rhs,
                               *(side for link in (cj.links or ())
                                 for side in (link[0], link[2])))
        if part))) or bool(_literals_beyond_float(cj))
    # the draws where the claim's own float arithmetic overflowed and
    # its sides have no exact reading, and the first of them
    overflowed, overflowed_at = 0, None
    # the draws where the claim's own side has no value, exact or float
    undecided, undecided_at = 0, None
    # the first draw whose exact side reading hit the fast cap; after it
    # no side is read exactly, and such draws are undecided unread
    capped_at = None
    # the first draw whose side the exact reader could not read
    unread_at = None
    # the draws not counted for their Decimal arithmetic, the first of
    # them, and why (`_decimal_rounding.REASONS`)
    rounded, rounded_at, rounded_why = 0, None, None
    from ._decimal_rounding import (UNSEEN, beyond_rounding, holds_decimal,
                                    may_touch_decimal, touched_decimal,
                                    watched)
    # whether a draw's computation can reach decimal arithmetic, so its
    # calls are read for the decimal contexts' own methods
    touches_decimal = may_touch_decimal(fn, *bound_funcs.values())
    pinned = _pinned_arg_sets(cj, len(kinds), kinds=list(kinds.values()))
    # `^n` holds n = 1: after every other draw, one more takes every free
    # axis that two parameters share, or that spans a matrix, at its
    # least size together (vectors of length 1 side by side, a 1 by 1
    # matrix), which no single container's floor can build alone; its
    # values come from a stream of their own, so the draws before it are
    # the ones the claim draws without it
    smallest_keys = {key for key, users in axis_users.items()
                     if key is not None and str(key).isidentifier()
                     and key not in resolver.fixed
                     and (len(users) > 1 or any(resolver.shapes[u].ndim >= 2
                                                for u in users))}
    smallest_trial = None
    if plan_dims and smallest_keys:
        smallest_trial = budget + len(pinned)
    # a literal argument in the claim's own call (`f(values, "nope",
    # 0.35)`) fixes that parameter to the literal; the call passes it
    # verbatim, so sampling must not overwrite it with a synthesized
    # value (which would misreport the witness, e.g. `"nope"` as 0).
    # a call by the function's own name is the same call as `f(...)`
    own = _own_names(cj, fn) & frozenset(ctx.extra or ())
    varied: set = set()
    variables = _claim_variables(cj, facts)
    literal_args = _literal_call_args(_spelled_as_f(cj.lhs, own),
                                      facts.params, varied, variables)
    if cj.rhs:
        literal_args.update(_literal_call_args(_spelled_as_f(cj.rhs, own),
                                               facts.params, varied, variables))
    literal_args = {p: v for p, v in literal_args.items() if p not in varied}
    written_by_the_call = frozenset(literal_args)
    # an argument the call passes, as written, that is None or an
    # infinity or nan: the run at it is the claim's call, never a
    # computation finding
    written_non_finite = (
        _passes_a_non_finite(_spelled_as_f(cj.lhs, own), variables)
        or _passes_a_non_finite(_spelled_as_f(cj.rhs or "", own), variables))
    # a library call's defaulted parameters the claim leaves alone stay
    # at their defaults, and a pinned one at its pin: fixed values, not
    # samples, and a pin is passed on every call of f
    kept_defaults, call_pins, _problem = call_defaults(fn, cj)
    literal_args.update({p: v for p, v in {**kept_defaults,
                                           **call_pins}.items()
                         if p in kinds and p not in literal_args})
    # the sampling line states only the parameters actually drawn; the
    # held ones are stated by the defaults note
    sampled_kinds = {p: k for p, k in kinds.items()
                     if p not in kept_defaults and p not in call_pins}
    # the domain box's corners replay with the recorded counterexamples,
    # before any random sampling
    pinned += [c for c in _domain_corners(kinds, cj_domain, literal_args)
               if c not in pinned]
    # and the solutions of the function's own guards inside the domain
    pinned += [c for c in _guard_points(fn, facts, kinds, cj_domain,
                                        literal_args)
               if c not in pinned]
    #: the points where both sides had no value at an infinity
    undefined_points: list = []
    call_raised = [None]   # the LABEL of the callee that raised, or None
    # the callee that last raised, with the arguments it was called with
    call_raised_at: list = [None]
    call_nan = [None]      # the LABEL of the first callee to return a NaN
    # the first callee to return a hole of another member (`pd.NA`, `NaT`,
    # a Decimal NaN), as `(label, member)`
    call_hole: list = [None]
    # the LABEL and sign of the first callee to return an infinity for
    # finite arguments, with that callee and the arguments it was called
    # with
    call_inf: list = [None, 0, None]
    # the first point where the float computation gave no value, or
    # missed the result beyond its precision, while the claim holds
    # there in exact arithmetic: the `[float]` line's witness, with the
    # conditioning words and record of a miss; or, when the probe stands
    # in for derive and no computation line was asked for, a finding
    computation_cx = None
    computation_note = None
    computation_meta: dict = {}
    computation_finding = None
    stands_in = _stands_in_for_derive(ctx)
    # on route "derive" the probe falsifies the mathematics only: a point
    # counts against the claim only where its exact reading fails it
    derive_falsifier = cj.route == "derive" and ctx.derive_undecided is not None
    # a library definition row: a failure only at a magnitude corner is a
    # finding about the library's computation, and the row stands
    from .compendium import library_key_of
    corner_row = (cj.name or "").split("@", 1)[0] == "definition" \
        and library_key_of(fn) is not None
    corner_finding = None
    # a loss a definition row's conditioning explains at a draw, and
    # what the conditioning says about the miss a falsification stands on
    conditioning_finding = None
    miss_conditioning = None
    # the side the claim's words make exact, when they settle it; the
    # draw decides where two claim words face each other
    claim_side = reference_side(cj)
    side = claim_side

    def _tagged(callee, label, inject=None):
        # a raise from the function under test (or a bound function) is
        # pedantic evidence; a raise from the law's own plumbing (a
        # malformed sum(...), a bad index, a wrong argument count) is a
        # broken sample, not a counterexample; attribution is the
        # difference
        try:
            sig = callable_signature(callee)
        except (TypeError, ValueError):
            sig = None
        # a complex result under a real claim is no value at all, the
        # same as a raise
        complex_raises = complex_is_a_raise(callee, cj_domain)

        def _wrapped(*a, **k):
            if inject and sig is not None:
                # each pinned parameter the call does not pass itself
                try:
                    given = sig.bind_partial(*a, **k).arguments
                except TypeError:
                    given = {}
                k = {**{p: v for p, v in inject.items() if p not in given},
                     **k}
            if sig is not None:
                try:
                    sig.bind(*a, **k)
                except TypeError:
                    raise   # the law called it wrong: untagged
            try:
                value = _exits.call(callee, *a, **k)
            except Exception:
                call_raised[0] = label
                call_raised_at[0] = (callee, a, k)
                raise
            if complex_raises and is_complex_value(value):
                call_raised[0] = label
                raise ComplexResult(label, value)
            if call_nan[0] is None and holds_nan(value):
                call_nan[0] = label
            elif call_hole[0] is None and missing_class(value) == "hole":
                from .domain import member_of
                call_hole[0] = (label, member_of(value) or "a hole")
            if call_inf[0] is None:
                sign = holds_inf(value)
                if sign and not any(
                        is_missing(v) or holds_nan(v) or holds_inf(v)
                        for v in (*a, *k.values())):
                    call_inf[:] = [label, sign, (callee, a, k)]
            return value
        return _wrapped

    # each call realises the drawn values as the parameters' runtime
    # types and observes the result as a plain value
    from .runtime_types import calling
    # a claim over vectors, matrices or tables evaluates them as numpy
    # arrays (so `x + y` is elementwise, never a list concatenation):
    # each function still receives its arguments as its own runtime
    # type, and what it returns is read back as an array
    from . import _linalg_eval
    from .matrices import _numpy
    array_ranks = _claim_array_ranks(cj_domain, fn, facts)
    array_names = [p for p in array_ranks
                   if p in kinds or p in (cj.free_vars or ())]
    as_arrays = bool(array_names) and _numpy() is not None
    # a witness names each argument the claim reads or passes, by name,
    # and each parameter held at its default or pin, the value it ran at
    arg_names, shown_names = _witness_labels(cj, kinds, cj_domain)
    shown_names = (shown_names | {p for p in {**kept_defaults, **call_pins,
                                              **literal_args}
                                  if p in kinds}
                   if shown_names is not None else None)
    table_columns = {p: _table_columns(p, cj, facts)
                     for p, k in kinds.items() if k == "table"}
    fn_call = calling(fn, facts, _declared_elements(cj_domain))
    original_bound = dict(bound_funcs or {})
    if as_arrays:
        fn_call = _linalg_eval.law_callable(fn_call)
        bound_funcs = {name: _bound_for_arrays(v)
                       for name, v in bound_funcs.items()}
    # f and the bound functions as the exact reading runs them, each
    # body read exactly and checked against its own float run
    # (`_exact_body.exact_callee`), built at the first exact evaluation
    exact_readings: list = []

    def _exact_calls() -> tuple:
        if not exact_readings:
            from ._exact_body import exact_callee
            f_exact = calling(exact_callee(fn), facts)
            bound_exact = {name: exact_callee(v)
                           for name, v in original_bound.items()}
            if as_arrays:
                f_exact = _linalg_eval.law_callable(f_exact)
                bound_exact = {name: _bound_for_arrays(v)
                               for name, v in bound_exact.items()}
            exact_readings.append((f_exact, bound_exact))
        return exact_readings[0]
    executed_record.refill_at = _refill_caller(fn_call, call_pins)
    from ._missing_policy import record_fills
    executed_record.fills = {
        **{p: fill for p in kinds
           if (fill := _fill_value((ctx.record_domain or {}).get(p) or cj_domain.get(p)
                                   )) is not None},
        **record_fills(fn, [p for p in kinds if not ((ctx.record_domain or {}).get(p)
                                                      or cj_domain.get(p))])}
    from ._missing_policy import Presence
    # a parameter the call fixes to a missing input (`commit=None`) is
    # drawn present too, so an absence f gives with it present is read as
    # another argument's, not as this parameter's
    from .probing import inputs_missing
    executed_record.presence = Presence(
        {p: k for p, k in kinds.items()
         if (p in sampled_kinds and p not in literal_args)
         or (p in literal_args and inputs_missing([literal_args[p]]))},
        {p: (ctx.record_domain or {}).get(p) or cj_domain.get(p) for p in kinds})
    from .domain import path_bindings_verdict
    path_bound = {p for p in kinds
                  if any(key.startswith(p + ".") or key.startswith(p + "[")
                         for key in cj_domain)}
    outside_draw = [False]

    def path_words(point_args) -> list:
        # what each path binding reached that is not a value, as a
        # witness names it: `d.note unset`, `o.lines[1] = null (hole)`
        from .domain import leaf_words, path_leaves, path_steps, path_text
        words: list = []
        for p, v in zip(kinds, point_args):
            if p not in path_bound:
                continue
            for key in cj_domain:
                if not (key.startswith(p + ".") or key.startswith(p + "[")):
                    continue
                for where, leaf in path_leaves(v, path_steps(key[len(p):])):
                    said = leaf_words(path_text(p, where), leaf)
                    if said is not None and said not in words:
                        words.append(said)
        return words

    # the paths the claim binds, whose absences and holes are missing
    # inputs as a parameter's are
    executed_record.paths = {p: [key for key in cj_domain
                                 if key.startswith(p + ".") or key.startswith(p + "[")]
                             for p in path_bound}

    def at_missing(point_args) -> bool:
        # a missing input: an argument that is or holds one, or a path
        # the claim binds that reached an absence or a hole
        return inputs_missing(point_args) or bool(path_words(point_args))

    def in_a_slot(v) -> bool:
        # the argument is missing, or a slot of its vector, matrix or
        # table is; a record's fields are reached by paths instead
        if missing_class(v) is not None:
            return True
        if isinstance(v, dict):
            return False
        if isinstance(v, (list, tuple, set, frozenset)):
            return any(in_a_slot(x) for x in v)
        if hasattr(v, "shape") or type(v).__module__.split(".")[0] in (
                "pandas", "polars"):
            return inputs_missing([v])
        return False

    def admitted_hole(point_args) -> bool:
        # a drawn argument holding a hole or absence the claim does not
        # list as one of its own points, one its type or a written
        # clause admits; held, literal and path-bound parameters aside
        return any(in_a_slot(v) and p not in literal_args
                   and p not in path_bound
                   and not _lists_sentinel(cj_domain.get(p))
                   for p, v in zip(kinds, point_args))

    def _point_text(point_args) -> str:
        # the witness's arguments, then what a path reached that is not
        # a value
        said = _fmt(tuple(point_args), arg_names, shown_names)
        words = path_words(point_args)
        return ", ".join([said, *words]) if words else said

    def _drawn_text(point_args) -> str:
        # the drawn arguments alone, the parameters held at their
        # defaults left out: a finding about the computation at a draw
        # names the draw, not the call's whole signature
        drawn = [(p, v) for p, v in zip(kinds, point_args)
                 if p in sampled_kinds]
        if not drawn or len(drawn) == len(kinds):
            return _point_text(point_args)
        return _fmt(tuple(v for _p, v in drawn), tuple(p for p, _v in drawn),
                    shown_names)

    def narrowed(p, draw):
        # a parameter with path bindings is drawn until every binding
        # holds, a bounded rejection; a point none satisfies is outside
        # the claim's domain. A draw a path reaches no value in (an
        # index past the end, a field holding None) is counted
        v = draw()
        if p not in path_bound:
            return v
        for _ in range(21):
            said = path_bindings_verdict(v, p, cj_domain)
            if said is None:
                return v
            if said == "no value":
                ctx.path_no_value += 1
            if _ == 20:
                outside_draw[0] = True
                return v
            v = draw()
        return v

    fn_tagged = f_call.wrap(_tagged(fn_call, "f", inject=call_pins))

    def f_nan_unread(env, lv, rv) -> bool:
        # whether the claim's sides never read a nan f returned: they
        # come out the same with every nan in f's output filled by v,
        # 2v and 0.9v (v = 1)
        if holds_nan(lv) or holds_nan(rv):
            return False
        from ._missing_policy import _same_output
        flags = (call_raised[0], call_nan[0], call_hole[0], list(call_inf))
        plain_f = _tagged(fn_call, "f", inject=call_pins)
        try:
            for fill in (1.0, 2.0, 0.9):
                env_filled = {**env, f_slot(code_l, code_r):
                              lambda *a, _fill=fill, **k:
                              _nan_filled(plain_f(*a, **k), _fill)}
                try:
                    lf = eval(code_l, {"__builtins__": {}}, env_filled)
                    rf = (eval(code_r, {"__builtins__": {}}, env_filled)
                          if code_r is not None else None)
                except Exception:
                    return False
                if not (_same_output(lf, lv) and _same_output(rf, rv)):
                    return False
            return True
        finally:
            call_raised[0], call_nan[0], call_hole[0] = flags[:3]
            call_inf[:] = flags[3]
    # a claim that names the function under test (`clamp(rate)`) calls f
    bound_tagged = {name: (f_call.wrap(_tagged(v, name)) if _is_under_test(v, fn)
                           else _tagged(v, name))
                    for name, v in bound_funcs.items()}
    # a bound function the claim only passes as an argument is passed
    # as the object the reference names
    for name in passed_not_called(cj.lhs, cj.rhs, original_bound):
        bound_tagged[name] = original_bound[name]
    # the lengths the samples inside the premise region actually had,
    # per sequence parameter, for the sampling note
    sequence_params = [p for p, k in kinds.items()
                       if k in SEQUENCE_KINDS or k == "table"]
    observed_lengths: dict = {}
    args: list = []
    from ._missing_words import DrawTally
    tally = DrawTally()
    # a draw is tallied when the row counted it
    tallied = checked
    main_rng = rng
    # the premise part with no value at the current draw, None where
    # every part read had one
    trial_unvalued = None
    # the premise part that could not compare its values at the current
    # draw, None where none
    trial_cannot_apply = None

    def draw_trial(trial: int, env: dict) -> list:
        # one trial's point, every random draw of the trial made here:
        # the sizes, then the parameters in `kinds` order (a recorded
        # point replayed, or each drawn by its kind), the premise's own
        # draws, then the claim's free names, which a point a path
        # binding leaves outside never draws
        nonlocal rng
        if trial == smallest_trial:
            rng = _random_mod.Random(_RNG_SEED + 2)
        outside_draw[0] = False
        # the first sampled trials are a claim's guaranteed small draws:
        # length 1 and a 1-by-1 matrix, then 1-by-n, then n-by-1
        small_round = trial - len(pinned) \
            if 0 <= trial - len(pinned) < 3 else None
        trial_sizes: dict = (
            _draw_trial_sizes(resolver, shape_lo, shape_hi, shape_groups, rng,
                              floor=small_round)
            if plan_dims and trial >= len(pinned) else {})
        if trial == smallest_trial:
            trial_sizes = {k: (max(1, (shape_lo or {}).get(k, 1))
                               if k in smallest_keys else size)
                           for k, size in trial_sizes.items()}
        args = []
        if trial < len(pinned):
            # a counterexample already on record replays before any
            # sampling: a past falsification stays caught forever, and
            # a fixed implementation must clear the exact point that
            # broke it before fresh evidence counts.
            for p, v in zip(kinds, pinned[trial]):
                v = as_typed(v, p)
                env[p] = v
                args.append(v)
        else:
            for p, k in kinds.items():
                if p in literal_args:
                    # the call fixes this parameter to a literal: use it
                    # verbatim for both the sample and the witness.
                    v = literal_args[p]
                    env[p] = v
                    args.append(v)
                    continue
                if k == "dict" and getattr(cj_domain.get(p), "base_type",
                                           None) == "L":
                    # a mapping parameter quantified over a language: the
                    # members ARE the mappings, drawn from the language
                    v = narrowed(p, lambda p=p, k=k: _synth(
                        k, rng, cj_domain.get(p), lap=language_laps.get(p)))
                    env[p] = v
                    args.append(v)
                    continue
                if k == "dict":
                    # a mapping parameter: synthesise a dict matching the
                    # nested key structure the body reads (from
                    # facts.tree), so `d["field"]`, `d["a"]["b"]` and
                    # `d.values()` all find what they expect.
                    from .symbolic._base import _dict_key_tree
                    tree_keys = (_dict_key_tree(facts.tree, p)
                                 if facts.tree is not None else {})
                    # a claim's binding of one key (`d.note in ...`)
                    # bounds what that key holds, its absence included
                    fields = {key[len(p) + 1:]: b for key, b in cj_domain.items()
                              if key.startswith(p + ".")
                              and key[len(p) + 1:].isidentifier()}
                    v = _synth_dict(tree_keys, rng, specials, fields=fields)
                    lap = missing_laps.get(p)
                    if lap is not None and lap.guaranteed_remaining():
                        # the absence the mapping's annotation admits,
                        # drawn once before the ordinary mappings
                        from ._sampling import WAIT
                        absent = lap.next()
                        if absent is not WAIT:
                            v = absent
                    env[p] = v
                    args.append(v)
                    continue
                if p in bundles and (cj_domain.get(p) is None or getattr(
                        cj_domain.get(p), "base_type", None) == "L"):
                    # an instance of the class, unless the claim binds the
                    # parameter to values itself: the binding is the draw
                    v = narrowed(p, lambda p=p: _synth_instance(
                        bundles[p], p, cj_domain, rng, specials))
                    env[p] = v
                    args.append(v)
                    continue
                if k == "table" and getattr(cj_domain.get(p), "base_type",
                                            None) != "L":
                    # a table: one equal-length column per name the
                    # claim or the body reads (a table language draws
                    # its own members below); a vector domain on the
                    # table (`for df in [0, 1]^n`) bounds every column
                    bound = sample_bound(p)
                    column = bound if len(getattr(bound, "dims", ())
                                          or ()) == 1 else None
                    # a fixed dimension on the table's vector domain is
                    # every column's length; a column's own binding
                    # (`for df.r in [0, 1]^n`) bounds that column
                    length = (trial_sizes.get(resolver.key(p, 0))
                              or rng.randint(1, 8))
                    v = {c: _synth("sequence", rng,
                                   _column_bound(cj_domain.get(f"{p}.{c}"), column),
                                   specials=specials, length=length,
                                   reach=pinf)
                         for c in table_columns[p]}
                    if p in containers:
                        v = containers[p].next(v, rng)
                    env[p] = v
                    args.append(v)
                    continue
                shape = resolver.shapes.get(p)
                if param_structures.get(p):
                    # a structure-marked matrix: synthesised WITH the
                    # declared property (symmetric, positive-definite,
                    # ...), entailment-closed, at the resolved square
                    # size; the marker narrows the domain to matrices
                    # that have the structure rather than any nested list
                    from . import matrices as _mtx
                    key = resolver.key(p, 0)
                    n = trial_sizes.get(key) or rng.randint(1, 5)
                    v = _mtx.synth_for(param_structures[p], n, rng)
                elif shape is not None and p not in as_values and (
                        shape.ndim >= 2
                        or (shape.ndim == 1 and k not in SEQUENCE_KINDS)):
                    # a matrix-shaped (marker-declared) parameter, or a
                    # space binding (`R^n`, `R^(n,n)`) on a parameter
                    # whose kind the signature does not state: the
                    # resolver nests to the axes, each leaf a fresh
                    # element draw, sizes fixed by the shape plan
                    # (shared marker dims agree by construction)
                    v = resolver.synth(
                        p, trial_sizes,
                        lambda: _synth("float", rng, sample_bound(p),
                                       specials=specials), rng)
                    if shape.ndim == 2:
                        from .matrices import rank_edge
                        v = rank_edge(v, trial)
                else:
                    # a scalar or 1-D sequence: _synth owns the element
                    # domain and the special-value shapes; the plan
                    # only fixes a 1-D length when a premise did
                    length = trial_sizes.get(resolver.key(p, 0))
                    if length is None and small_round == 0 \
                            and k in SEQUENCE_KINDS:
                        length = 1
                    v = narrowed(p, lambda p=p, k=k, length=length: _synth(
                        k, rng, sample_bound(p),
                        specials=specials, extra=critical_hints.get(p),
                        extra_cycle=extra_cycles.get(p),
                        length=length,
                        lap=language_laps.get(p) or missing_laps.get(p),
                        reach=pinf))
                if p in containers and isinstance(v, (list, tuple)) \
                        and trial != smallest_trial:
                    # the floor's degenerate containers first, then
                    # draws carrying holes
                    # a binding the claim left to the signature draws its
                    # holes from a stream of its own, so the values the
                    # claim draws are the ones it drew without them
                    v = containers[p].next(list(v), implied_rng if p in ctx.implied
                                           else rng)
                v = as_typed(v, p)
                env[p] = v
                args.append(v)
            for p, draw in premise_draws.items():
                # an equality premise fixes this parameter's draw, so
                # the sample lies on the premise by construction
                if p in literal_args:
                    continue
                v = as_typed(draw(rng, trial_sizes.get(resolver.key(p, 0))), p)
                env[p] = v
                args[list(kinds).index(p)] = v
        if outside_draw[0]:
            return args
        for a_name in aux:
            # eps/epsilon/ε resolve to the claim's own declared
            # tolerance, not a random aux value, same convention as
            # the derive route (symbolic.py's try_prove). An aux name
            # with its own declared bound in cj_domain (a `let name
            # be bounds` free variable) is sampled respecting that
            # bound; "float" is a placeholder kind here, not a
            # commitment to real-valued sampling: _synth dispatches
            # on the bound's own shape first (Domain/frozenset/"Z"/
            # "N" all override it), so an explicit `⊂ Z` refinement
            # on the free variable's own declaration still samples
            # integers regardless. Anything genuinely undeclared
            # keeps the old fixed uniform(-5, 5); there's no bound
            # to respect for a name nobody ever gave one.
            if a_name in ("eps", "epsilon", "ε"):
                from ._tolerance import bare as _bare_tolerance
                env[a_name] = (_bare_tolerance(cj.tolerance,
                                               f"{a_name} in the claim")
                               if cj.tolerance is not None
                               else DEFAULT_TOLERANCE)
            elif getattr(cj_domain.get(a_name), "dims", ()):
                # a declared vector or matrix (`let b be R^n`): each
                # axis named by a dimension the parameters carry takes
                # that dimension's size in this trial
                env[a_name] = _free_array(cj_domain[a_name], resolver,
                                          trial_sizes, env, rng, specials)
            elif a_name in cj_domain:
                env[a_name] = _synth("float", rng, cj_domain[a_name], specials=specials)
            else:
                env[a_name] = rng.uniform(-5, 5)
        return args

    def draw_premise_aux(env: dict) -> None:
        # the names only the assuming clause reads, each a free draw
        for a_name in sorted(assum_eval.aux):
            if a_name not in env:
                env[a_name] = rng.uniform(-5, 5)

    # the plan's counts: the trials run, those a recorded point or a
    # first lap forced, the points that reached the call, and why each
    # of the others did not
    laps = [specials, *extra_cycles.values(), *language_laps.values(),
            *missing_laps.values()]
    drawn_count, forced_count, called_count = 0, 0, 0
    outside_by: dict = {}

    def disposed(reason: str) -> None:
        # one drawn point that does not reach the call, and why
        outside_by[reason] = outside_by.get(reason, 0) + 1
        if replay is not None:
            replay.record(dict(zip(kinds, args)), reason)

    for trial in range(budget + len(pinned) + (smallest_trial is not None)):
        if replay is not None and trial >= replay.plan.drawn:
            break
        trial_unvalued = None
        trial_cannot_apply = None
        if checked > tallied:
            tally.add(dict(zip(kinds, args)))
            tallied = checked
        f_call.record(executed_record, dict(zip(kinds, args)))
        call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
        # MATH_CONSTANTS before the per-trial parameter assignment
        # below, so a parameter named `e`/`pi` overrides the constant
        # (precedence identical to the derive route)
        env = {"f": fn_tagged, F_CALL: fn_tagged, **_SAFE_FUNCS,
               **_linalg_eval.FUNCTIONS, **MATH_CONSTANTS, **bound_tagged}
        lap_state = ([lap._dispensed for lap in laps],
                     [c.remaining() for c in containers.values()])
        args = draw_trial(trial, env)
        drawn_count += 1
        if trial < len(pinned) or any(
                lap._dispensed != was and was < lap.lap_size()
                for lap, was in zip(laps, lap_state[0])) or any(
                c.remaining() != was
                for c, was in zip(containers.values(), lap_state[1])):
            forced_count += 1
        if outside_draw[0]:
            # a path binding no draw satisfied: the point is outside the
            # claim's domain, so it neither confirms nor denies anything
            disposed("path")
            continue
        if not all(_sample_in_domain(env[p], cj_domain.get(p))
                   for p in [*kinds, *aux] if p in env and p not in literal_args):
            # a point outside the declared domain says nothing about the
            # claim: a recorded counterexample from a wider domain, or a
            # draw that rounded past an open or fractional end, is
            # rejected before the function is called
            disposed("domain")
            continue
        if assum_solved is not None and trial >= len(pinned):
            # place the sample exactly on the assumed equality surface:
            # the solved-out coordinate is computed from the others,
            # then held to its own declared bound like any draw
            if not _premises.place_solved(assum_solved, env, cj_domain):
                disposed("placement")
                continue
            p_name = assum_solved[0]
            if p_name in kinds and p_name in env:
                args[list(kinds).index(p_name)] = env[p_name]
        if as_arrays:
            for p in array_names:
                if p in env:
                    env[p] = _linalg_eval.as_array(env[p])
        # marker dim names (Shape("m","n")) become real quantities the
        # premise and law can reference, read off this trial's shapes
        resolver.bind_env(env, {p: env[p] for p in kinds if p in env})
        if assum_eval is not None:
            # the claim only quantifies over the region the assuming
            # clause carves out: a sample violating ANY conjunct
            # neither confirms nor denies anything (rejection sampling)
            draw_premise_aux(env)
            decided = _premises.decides(assum_eval, {**env, **premise_words})
            if decided is False or (isinstance(decided, str)
                                    and at_missing(args)):
                # outside the premise; at a missing input a premise part
                # with no value is outside it too, as the missing input
                # is classified, never judged
                disposed("premise")
                continue
            if isinstance(decided, _premises.CannotApply):
                # a comparison that cannot apply to its values is not
                # false: the draw is judged by the claim
                trial_cannot_apply = str(decided)
            elif isinstance(decided, str):
                # a premise part with no value at the draw neither admits
                # nor excludes it: the draw passes where the claim holds,
                # and is undecided where it fails
                trial_unvalued = decided
        called_count += 1
        if replay is not None:
            # a replay draws the point and never calls f
            replay.record(dict(zip(kinds, args)), "called")
            continue
        if not drew_critical and setup.is_critical_draw(
                {p: env.get(p) for p in kinds}):
            drew_critical = True
        for p in sequence_params:
            if isinstance(env.get(p), (list, tuple)) or (
                    _linalg_eval.is_array(env.get(p)) and env[p].ndim >= 1):
                observed_lengths.setdefault(p, set()).add(
                    _shapes.observed_shape(env[p]) or (len(env[p]),))
        if cj.relation == "raises" and completed_at(args):
            # a missing input the type admitted and the claim did not
            # list: what the call does there is classified, not judged
            try:
                eval(code_l, {"__builtins__": {}}, env)
            except Exception:
                pass
            executed_record.classified += 1
            continue
        if cj.relation == "raises":
            # the claim is that the call raises: returning any value is
            # the counterexample, raising the wrong type falsifies a
            # typed raises claim, raising right is a pass
            try:
                v = eval(code_l, {"__builtins__": {}}, env)
            except Exception as e:
                if raised_type is not None and not isinstance(e, raised_type):
                    # only a raise the claim does not expect can be the
                    # draw's defect
                    defect = _draw_defect(ctx, fn, call_raised, call_raised_at, e)
                    if defect is not None:
                        return _draw_defect_row(ctx, statement, note, defect)
                    checked += 1
                    cx = (f"{_point_text(args)}: raised "
                          f"{_exits.exception_name(e)}, claimed {cj.rhs}")
                    break
                checked += 1
                continue
            checked += 1
            cx = f"{_point_text(args)}: returned {v!r} instead of raising"
            break
        try:
            with watched(touches_decimal or holds_decimal(list(args))) \
                    as watch:
                lv = eval(code_l, {"__builtins__": {}}, env)
                rv = eval(code_r, {"__builtins__": {}}, env) if code_r is not None else None
                ctx.f_returned = True  # :draft
        except Exception as e:
            if not call_raised[0] and admitted_hole(args):
                # the claim's own words at a hole or absence it only
                # admits: classified, the companions judge f there
                executed_record.classified += 1
                continue
            if not call_raised[0] and not at_missing(args) and (
                    call_nan[0] == "f" or call_inf[0] is not None):
                # the code gave no value at a finite input, whatever the
                # claim's own float side does there
                checked += 1
                cx = (f"{_point_text(args)}: "
                      + (f"{call_inf[0]} returned "
                         f"{'-inf' if call_inf[1] < 0 else 'inf'}"
                         if call_inf[0] is not None else "f returned nan")
                      + ", and no value for a finite input")
                break
            if not call_raised[0] and long_literals and cj.tolerance is None:
                # the claim's own side raised on its float evaluation,
                # which reads a long literal rounded: decided on the
                # number written where the sides can be read exactly
                written = _exact_verdict(cj, code_l, code_r, env,
                                         *_exact_calls())
                call_raised[0] = call_nan[0] = call_inf[0] = None
                call_hole[0] = None
                if written is True:
                    checked += 1
                    continue
                if written is False:
                    checked += 1
                    cx = (f"{_point_text(args)}: the claim is false here, "
                          f"its own side read exactly as written")
                    break
            if call_raised[0] or not claim_side_has_no_value(e):
                reading = None
            elif capped_at is not None:
                reading = "capped"
            else:
                reading = _claim_side_valued_exactly(
                    code_l, code_r, env, {"f": fn_call, **bound_funcs})
                if reading == "capped":
                    capped_at = _point_text(args)
                if reading == "unread" and unread_at is None:
                    unread_at = _point_text(args)
            if reading in ("valued", "unread", "capped"):
                # the division by zero, or the argument outside a
                # function's real domain, is the float evaluation's
                # alone (an underflow to 0.0): read exactly, the claim's
                # side has a value here, so the point is no
                # counterexample and is left undecided. A side the
                # exact reader cannot read, a reading that hits the
                # cap, and every such draw after the cap, are left
                # undecided too.
                call_raised[0] = call_nan[0] = call_inf[0] = None
                call_hole[0] = None
                if undecided_at is None and reading == "unread":
                    undecided_at = (
                        f"{_point_text(args)}: the claim's own "  # :draft
                        f"side has no float value ({e}), and it has no "
                        f"exact reading")
                if undecided_at is None and reading == "capped":
                    undecided_at = (
                        f"{_point_text(args)}: the claim's own "  # :draft
                        f"side has no float value ({e})")
                if undecided_at is None:
                    undecided_at = (
                        f"{_point_text(args)}: the claim's own "  # :draft
                        f"side divided by a float that rounded "
                        f"to zero, while read exactly it has a "
                        f"value" if isinstance(e, ZeroDivisionError) else
                        f"{_point_text(args)}: the claim's own "  # :draft
                        f"side has no float value ({e}) because a float "
                        f"before it rounded, while read exactly it has a "
                        f"value")
                undecided += 1
                continue
            if not call_raised[0]:
                if isinstance(e, (IndexError, ZeroDivisionError)):
                    # the claim's own expression has no value at this
                    # in-domain point: an index outside a sequence it
                    # reads (a literal `[9]` past the end of a result),
                    # or a division by zero
                    checked += 1
                    cx = (f"{_fmt(tuple(args), arg_names, shown_names)}: "
                          f"the claim's own expression raised "
                          f"{type(e).__name__} ({e}); narrow the claim's "
                          f"domain to where it has a value")
                    break
                elif claim_side_has_no_value(e):
                    # the claim's own side has no real value at this
                    # in-domain point: the claim is wrong there
                    checked += 1
                    cx = (f"{_fmt(tuple(args), arg_names, shown_names)}: "
                          f"the claim's own side has no real value here "
                          f"({e}); narrow the claim's domain to where "
                          f"every side of it is real")
                    break
                # the claim's own side has no float value here: read
                # exactly when it can be (`_exact_side`), else the draw
                # is undecided and the claim cannot hold
                call_raised[0] = call_nan[0] = call_inf[0] = None
                decided = _exactly_decided(
                    cj, code_l, code_r, env, {"f": fn_call, **bound_funcs},
                    None, side=side)
                if decided is True and _exactly_decided(
                        cj, code_l, code_r, env,
                        {"f": fn_call, **bound_funcs}, None,
                        within=_exact_slack(cj), side=side) is not True:
                    # it passes only within the tolerance: the
                    # mathematics at the point decides
                    decided = _exact_verdict(cj, code_l, code_r, env,
                                             *_exact_calls())
                    if decided is None:
                        call_raised[0] = call_nan[0] = call_inf[0] = None
                        call_hole[0] = None
                        inconclusive += 1
                        continue
                call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
                if decided is None:
                    if undecided_at is None:
                        undecided_at = (f"{_point_text(args)}: the claim's own "
                                        f"side raised {_exits.exception_name(e)} "
                                        f"({e})")
                    undecided += 1
                    continue
                checked += 1
                if decided is False:
                    cx = (f"{_point_text(args)}: the claim is false here, "
                          f"its own side read exactly")
                    break
                continue
            if ctx.exclude_own_guards and call_raised[0] == "f" \
                    and deliberate_raise(e, fn):
                # a draw f's own guard refuses is outside the working
                # domain of a claim that binds none: never a trial
                ctx.guard_refused += 1
                continue
            if ctx.assume_defined and call_raised[0] == "f":
                # `assuming is_defined(f)`: a sample where F raises is
                # outside the quantified region, rejected. A raise
                # from a BOUND function is not excused: is_defined(f)
                # says nothing about g, and the pedantic reading stands
                continue
            if at_missing(args) and not asks_missing:
                # a raise at a missing input is classified into the
                # executed missing inputs, never judged
                executed_record.classified += 1
                continue
            # a raise at a floating-point BOUNDARY: sin(m)^2 + cos(m)^2
            # can round to 1.0000000000000002 and push acos past its
            # edge at an isolated float, however exact the mathematics
            # is. It is still a raise at an in-domain point, so it
            # falsifies like any other; when every input nudged within
            # the tolerance evaluates AND satisfies the claim, the
            # counterexample names it as sub-epsilon fragility (stratum
            # 5.6) with the clamp remedy instead of the domain one. An
            # isolated pole passes the same nudge test, so the exact
            # mathematics at the point decides between the two.
            boundary = False
            # a refusal by the function's own mathema guard is the guard
            # doing its job at its own boundary, never a float wobble;
            # a tolerance kind gives no single width to nudge within, so
            # under one the raise stands as an ordinary raise
            from .authoring import DomainError as _GuardRefusal
            refused = isinstance(e, _GuardRefusal) \
                or isinstance(cj.tolerance, ToleranceKind)
            slack = (DEFAULT_TOLERANCE if cj.tolerance is None or refused
                     else cj.tolerance)
            for direction in ((1.0, -1.0) if not refused else ()):
                jenv = dict(env)
                for p in kinds:
                    v = jenv[p]
                    if isinstance(v, float):
                        jenv[p] = v * (1.0 + direction * slack) \
                            + direction * slack * 1e-3
                try:
                    jl = eval(code_l, {"__builtins__": {}}, jenv)
                    jr = eval(code_r, {"__builtins__": {}}, jenv)
                    jok = (_close(jl, jr, tolerance=slack,
                                  rel_tol=_declared_rel_tol(cj))
                           if cj.relation in ("==", "~=") else
                           values_differ(jl, jr, tolerance=slack,
                                         rel_tol=_declared_rel_tol(cj))
                           if cj.relation == "!=" else
                           jl <= jr + slack if cj.relation == "<=" else
                           jl >= jr - slack)
                except Exception:
                    continue
                if jok:
                    boundary = True
                    break
            # the exact mathematics at the raising call: True at a pole
            # (a raise region of f holds there), False where f has a
            # value, None when it cannot be read
            exact_raise = None
            if boundary and call_raised[0] == "f" \
                    and call_raised_at[0] is not None:
                _callee, call_args, call_kwargs = call_raised_at[0]
                exact_raise = _exactly_raises_at(fn, facts, call_args,
                                                 call_kwargs)
            if boundary and exact_raise is not True:
                checked += 1
                cx = (f"{_point_text(args)}: raised {_exits.exception_name(e)} at a "
                      f"floating-point boundary (the same inputs nudged "
                      f"within ε evaluate cleanly), a clamp at the raising "
                      f"operation's argument would remove the instability"
                      + ("" if exact_raise is False else
                         " if the exact mathematics has a value there"))
                cx_stratum = {"blame": "implementation",
                              "cause": "implementation:sub-epsilon-boundary",
                              "representation": "f64",
                              "witness": _point_text(args)}
                if exact_raise is False:
                    # f has a value at the exact point and the nudged
                    # inputs satisfy the claim: the failure lives in the
                    # number representation's last ulp
                    cx_stratum = {"mathematics": "sound", **cx_stratum}
                break
            # a TypeError or AttributeError at an operation on a value
            # whose shape only the code suggested is a defect of the draw
            defect = _draw_defect(ctx, fn, call_raised, call_raised_at, e)
            if defect is not None:
                return _draw_defect_row(ctx, statement, note, defect)
            # a TypeError under a NON-INTEGER sample against a callable
            # with an int-typed parameter is a claim-domain
            # misspecification, not a counterexample: the sampled point
            # violates the signature's own type contract (range(7.7),
            # observed live via a float-typed twin bound to an
            # int-typed loop), so falsifying would blame the function
            # for the claim's missing `subset Z`. Say so loudly and
            # skip; a TypeError at all-integral samples still
            # falsifies like any other raise.
            if isinstance(e, TypeError):
                raiser = fn if call_raised[0] == "f" \
                    else bound_funcs.get(call_raised[0])
                int_params = _int_annotated_params(raiser)
                nonint = [p2 for p2, v2 in zip(kinds, args)
                          if p2 in int_params and isinstance(v2, float)
                          and not float(v2).is_integer()]
                if not nonint:
                    nonint = [p2 for p2, v2 in zip(kinds, args)
                              if isinstance(v2, float)
                              and not float(v2).is_integer()]
                if int_params and nonint:
                    return Probe(
                        cj.name, statement, "skipped:misspecified",
                        route=None,
                        note=f"{note}; {call_raised[0]} raised TypeError at "
                             f"{_point_text(args)}: parameter(s) "
                             f"{', '.join(int_params)} of "
                             f"{call_raised[0]} are int-typed but the "
                             f"claim's domain admits non-integers "
                             f"({', '.join(nonint)}); add `subset Z` "
                             f"to the integer variable's domain")
            # a raise on the list realisation of a parameter the body
            # uses as a vector, matrix or table while the signature
            # names no runtime type for it, in a module importing a
            # library with a runtime type adapter: the list was the
            # wrong object to hand the function, a misspecification of
            # the parameter's type, never a counterexample
            if call_raised[0] == "f" and isinstance(
                    e, (TypeError, ValueError, AttributeError)):
                hints = facts.runtime_hints or {}
                listed = [hints[p2]["text"] for p2, v2 in zip(kinds, args)
                          if p2 in hints and isinstance(v2, (list, tuple))]
                if listed:
                    return Probe(
                        cj.name, statement, "skipped:misspecified",
                        route=None,
                        note=f"{note}; f raised {_exits.exception_name(e)} at "
                             f"{_point_text(args)}, sampled as a list: "
                             + "; ".join(listed))
            # a raise is not a value: the claim asserts an equality or
            # ordering AT this in-domain point, and there is nothing on
            # one side to compare, pedantically, that falsifies it.
            checked += 1
            if isinstance(e, ComplexResult):
                cx = (f"{_point_text(args)}: {e}, which a real claim reads "
                      f"as a raise; narrow the claim's domain to where every "
                      f"call is real, or annotate the function complex")
                break
            cx = (f"{_point_text(args)}: raised {_exits.exception_name(e)}, narrow "
                  "the claim's domain to where every call returns, or state "
                  "the raising region as its own raises(...) claim")
            cx_stratum = ({"mathematics": "unsound", "blame": "claim",
                           "witness": _point_text(args)}
                          if exact_raise is True else
                          _machine_failure_stratum(e, _point_text(args)))
            break
        if watch.unread(lv, rv):
            # a Decimal from a run not read: every later draw is read
            touched_decimal(fn, *bound_funcs.values())
            touches_decimal = True
        if watch.rounded and beyond_rounding(
                lv, rv, cj.relation, watch.precision,
                lambda a, b: relation_within(
                    a, b, cj.relation, cj.tolerance, 0.0, claim_side,
                    exact_inequality=cj.tolerance is None)):
            # the executed sides miss by more than rounding to the
            # context's precision can account for: a witness
            checked += 1
            cx = (f"{_point_text(args)}: {lv!r} vs {rv!r}, where a Decimal "
                  f"operation rounded, by more than rounding of the final values to "
                  f"{watch.precision} digits can account for")
            break
        unseen = False
        if not watch.rounded and (holds_decimal(lv) or holds_decimal(rv)):
            # a Decimal no watched context rounded, with no exact
            # reading: it may have rounded where no flag was read
            made = list(f_call.calls)
            unseen = _exact_verdict(cj, code_l, code_r, env,
                                    *_exact_calls()) is None
            f_call.calls = made
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
        if unseen and beyond_rounding(
                lv, rv, cj.relation, watch.precision,
                lambda a, b: relation_within(
                    a, b, cj.relation, cj.tolerance, 0.0, claim_side,
                    exact_inequality=cj.tolerance is None)):
            # a Decimal that may have rounded unseen, missing by more than
            # rounding to the smallest precision watched can account
            # for: the executed values are a witness
            checked += 1
            cx = (f"{_point_text(args)}: {lv!r} vs {rv!r}, where a Decimal "
                  f"operation may have rounded unseen, by more than rounding "
                  f"of the final values to {watch.precision} digits can "
                  f"account for")
            break
        if watch.rounded or unseen:
            # a Decimal operation rounded: the sides are neither the
            # mathematics nor float64 values, and the draw is not counted
            rounded += 1
            if rounded_at is None:
                rounded_at = _point_text(args)
                rounded_why = watch.reason if watch.rounded else UNSEEN
            continue
        if cj.relation in ("in", "not in") and not asks_missing \
                and at_missing(args) \
                and classified(args, f_call.outputs() or [lv, rv]):
            # membership in a set of values at a missing input that came
            # back missing: classified, as a value claim's point is
            executed_record.classified += 1
            continue
        if cj.relation in ("in", "not in"):
            # membership is exact: a value is in the language or the
            # set, or it is not, and a missing value is in neither
            # unless the right-hand side admits it in so many words
            if cj.rhs_bound is not None:
                # a named axis of the output's space takes the size this
                # trial bound to the name
                sizes = _shapes.axis_sizes(cj_domain, {p: env[p] for p in kinds if p in env})
                member = _membership_member(lv, cj.rhs_bound, sizes)
            else:
                try:
                    member = bool(lv in rv)  # type: ignore[operator]
                except (TypeError, ValueError):
                    # a value that cannot be looked up in this rhs (an
                    # array's membership has no single truth value):
                    # unanswerable at this point, not a counterexample
                    continue
            checked += 1
            if member != (cj.relation == "in"):
                if as_arrays:
                    lv = _linalg_eval.shown(lv)
                cx = (f"{_point_text(args)}: {lv!r} is "
                      f"{'not ' if cj.relation == 'in' else ''}in {cj.rhs}")
                break
            continue
        missing_in = at_missing(args)
        from .gates import _both_undefined, _infinite_arguments
        if not missing_in and _both_undefined(lv, rv) \
                and _infinite_arguments(tuple(args), {}):
            # both sides have no value at an infinity the claim names:
            # the point is undecided, never a counterexample
            if _point_text(args) not in undefined_points:
                undefined_points.append(_point_text(args))
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
            continue
        if missing_in and (admitted_hole(args)
                           or classified(args, f_call.outputs() or [lv, rv])):
            # an admitted hole, or a missing output at a listed one:
            # classified into the executed missing inputs, never judged;
            # the missing and absence companions judge what f does there
            executed_record.classified += 1
            continue
        from ._exact_side import some_side_is_finite
        float_gave_out = not missing_in and (
            call_hole[0] is not None or holds_nan(lv) or holds_nan(rv)
            or (call_nan[0] == "f" and not f_nan_unread(env, lv, rv))
            or (call_inf[0] is not None and not (
                same_infinity(lv, rv)
                and cj.relation in ("==", "~=", "<=", ">=")
                and not some_side_is_finite(code_l, code_r, env,
                                            {"f": fn_call, **bound_funcs}))))
        if corner_row and _magnitude_corner(args) and (
                float_gave_out or call_inf[0] is not None
                or call_nan[0] == "f" or holds_nan(lv) or holds_nan(rv)):
            # a definition row's library gave no value at a magnitude
            # corner: a finding about its computation, not a wrong model
            checked += 1
            if corner_finding is None:
                corner_finding = _drawn_text(args)
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
            continue
        exact_at = (_exact_verdict(cj, code_l, code_r, env, *_exact_calls())
                    if float_gave_out and (ctx.companion_mode == "spawn"
                                           or stands_in) else None)
        # on the derive route an infinity from finite inputs at a point
        # with no exact reading of the claim is read from the callee's
        # own evidence (`_nonfinite_cause`): no value (a pole numpy
        # reports, the body's own infinity) is a counterexample, an
        # overflow is a finding about the computation, and an infinity
        # nothing tells either way is no counterexample; a nan or a hole
        # there is no value in any reading, and stays one
        inf_cause = "no value"
        if (derive_falsifier and exact_at is None
                and call_inf[0] is not None and call_nan[0] is None
                and call_hole[0] is None):
            from .claim_families import _nonfinite_cause
            callee, inf_args, inf_kwargs = call_inf[2]
            inf_cause = _nonfinite_cause(callee, math.inf * call_inf[1],
                                         None, inf_args, inf_kwargs)
        derive_overflow = inf_cause != "no value"
        if float_gave_out and (ctx.companion_mode == "spawn" or stands_in) \
                and (exact_at is True or derive_overflow) \
                and not written_non_finite:
            # the float computation gave no value (an overflow to inf or
            # nan) where the claim holds in exact arithmetic: a failure
            # of the computation, carried by the `[float]` line; where the
            # probe stands in for derive and no computation line was asked
            # for, a finding
            checked += 1
            gave = (f"{call_hole[0][0]} returned {call_hole[0][1]}"
                    if call_hole[0] is not None
                    else f"{call_nan[0]} returned nan" if call_nan[0] is not None
                    else f"{call_inf[0]} returned "
                         f"{'-inf' if call_inf[1] < 0 else 'inf'}"
                    if call_inf[0] is not None else
                    f"{_linalg_eval.shown(lv)!r} vs "
                    f"{_linalg_eval.shown(rv)!r}")
            if ctx.companion_mode == "spawn":
                if computation_cx is None:
                    computation_cx = f"{_point_text(args)}: {gave}"
                    ctx.companion_witness = dict(zip(kinds, args))
            elif computation_finding is None:
                computation_finding = (
                    f"the {_representation_word(cj_domain, facts)} computation "
                    f"gave no value at {_point_text(args)} ({gave}), where the "
                    f"claim holds in exact arithmetic: a finding about the "
                    f"computation" if exact_at is True else
                    f"the {_representation_word(cj_domain, facts)} computation "
                    f"gave no value at {_point_text(args)} ({gave}), an "
                    f"overflow of the computation from finite inputs (an "
                    f"overflow error, numpy's overflow flag, or {call_inf[0]} "
                    f"read exactly there is finite), so on the derive route "
                    f"that point is no counterexample"
                    if inf_cause == "overflow" else
                    f"the {_representation_word(cj_domain, facts)} computation "
                    f"gave no value at {_point_text(args)} ({gave}), where the "
                    f"claim has no exact reading to tell an overflow from a "
                    f"pole, so on the derive route that point is no "
                    f"counterexample")
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
            continue
        if not missing_in and call_hole[0] is not None:
            # a hole of any member computed from inputs that are not
            # missing is no value, as a NaN is
            checked += 1
            cx = f"{_point_text(args)}: {call_hole[0][0]} returned {call_hole[0][1]}"
            break
        if not missing_in and (holds_nan(lv) or holds_nan(rv) or (
                call_nan[0] == "f" and not f_nan_unread(env, lv, rv))):
            # a NaN computed from inputs that are not missing is no
            # value, like a raise: every value relation fails at this
            # in-domain point, `!=` included, and the witness names
            # the callee that returned it; f's own nan fails it even
            # where the claim's words read past it (`sum(f(xs))`), and
            # not where the claim never reads that slot (`f(a)[1:]`)
            checked += 1
            cx = (f"{_point_text(args)}: {call_nan[0]} returned nan"
                  if call_nan[0] is not None else
                  f"{_point_text(args)}: "
                  f"{_linalg_eval.shown(lv)!r} vs "
                  f"{_linalg_eval.shown(rv)!r}, and a nan is no value")
            break
        if call_inf[0] is not None and same_infinity(lv, rv) \
                and not some_side_is_finite(code_l, code_r, env,
                                            {"f": fn_call, **bound_funcs}):
            # both sides overflow toward the same infinity: one
            # extended-real point, so the point reads as two equal
            # values (a NaN never gets here, it agrees with nothing);
            # where a side read exactly is finite, the code overflowed
            # and the infinity is no value (below)
            checked += 1
            if cj.relation in ("==", "~=", "<=", ">="):
                continue
            cx = (f"{_point_text(args)}: both sides are "
                  f"{'-inf' if call_inf[1] < 0 else 'inf'}, the same point, "
                  f"which {cj.relation} does not admit")
            break
        if call_inf[0] is not None:
            # an infinity a callee returned for finite arguments is an
            # overflow or a pole, the computation not producing a value
            # (the case where `math` raises): against a value, or the
            # opposite infinity, every value relation fails
            checked += 1
            cx = (f"{_point_text(args)}: {call_inf[0]} returned "
                  f"{'-inf' if call_inf[1] < 0 else 'inf'}, and an "
                  f"infinity for a finite input is no value")
            break
        if not missing_in and "absent" in (missing_class(lv), missing_class(rv)):
            # a None f returned from present inputs is the absence policy
            # line's fact: declared by the return type, or flagged there
            from ._missing_words import (absence_agrees, absence_words,
                                         undeclared_none_words)
            if any(o is None for o in f_call.outputs()):
                if declared_return:
                    executed_record.returned_absent(dict(zip(kinds, args)),
                                                    declared_return)
                else:
                    from .policy import record_introduced
                    record_introduced(dict(zip(kinds, args)))
                    if absence_agrees(lv, rv, cj.relation) and not states_none:
                        # a None neither the return type nor the claim
                        # declares is no value, though both sides are that
                        # None
                        checked += 1
                        cx = (f"{_point_text(args)}: "
                              f"{undeclared_none_words(fn)}")
                        break
            if absence_agrees(lv, rv, cj.relation):
                # absence compares as absence: None agrees with None
                checked += 1
                continue
            if declared_return and any(o is None for o in f_call.outputs()):
                # a None the return type declares, against a value or
                # under a relation absence does not admit: recorded above,
                # not judged
                continue
            # an absence against a value, under != or under an ordering
            # fails every relation
            checked += 1
            cx = (f"{_point_text(args)}: "
                  f"{_linalg_eval.shown(lv)!r} vs {_linalg_eval.shown(rv)!r}, "
                  f"{absence_words(lv, rv, cj.relation)}")
            break
        if missing_in:
            # the code returned a value at a missing input: judged as
            # usual, a side the law left without a value failing
            ok = relation_within(lv, rv, cj.relation, cj.tolerance, 0.0, side,
                                 exact_inequality=cj.tolerance is None)
            if ok is False:
                ok = _exactly_decided(
                    cj, code_l, code_r, env, {"f": fn_call, **bound_funcs},
                    ok, side=side)
                call_raised[0] = call_nan[0] = call_inf[0] = None
            if ok is None:
                continue
            checked += 1
            if ok is False:
                cx = (f"{_point_text(args)}: "
                      f"{_linalg_eval.shown(lv)!r} vs {_linalg_eval.shown(rv)!r}")
                break
            continue
        checked += 1
        # a declared tolerance governs the comparison outright; the
        # 1e-9 default is only a floating-point-representation fudge
        # factor for claims that never declared one, and must not
        # swamp a genuinely smaller declared tolerance (e.g. ε used
        # as the claim's own bound, where 1e-9 could dominate it)
        slack = cj.tolerance if cj.tolerance is not None else DEFAULT_TOLERANCE
        # `~=` (approximately equal) is not a separate comparison: it
        # is exactly what a toleranced `==` already means, kept as
        # its own relation token only so to_latex() can still render
        # \approx (see grammar.py's _UNICODE).
        # strict relations get NO tolerance credit: `>` at measured
        # equality is not supported (0 > 0 must fail, or a claim false
        # at every point can ride the slack to "holds"); tolerance
        # relieves only the closed relations, whose truth a float wobble
        # can obscure but not create. A matrix/array-valued side (a
        # function returning a matrix, `0 <= f(X) <= 1`) is compared
        # ELEMENTWISE: an ordering holds iff it holds at every element,
        # a scalar read at each; under `==`, `~=` and `!=` a number against
        # a matrix is a different shape.
        if as_arrays:
            lv, rv = _linalg_eval.comparable(lv, rv)
        # the claim read exactly decides where it can be (the code's
        # results as the values it returned): a float claim side that
        # rounds the way the code does would agree with it and hide the
        # code's error. Every comparison is within the one computation
        # allowance (`_allowance`): the absolute part never exceeds the
        # relative part of the result
        # f is read exactly as the claim calls it, its pins passed
        callees = {"f": _with_pins(fn_call, call_pins), **bound_funcs}
        exact_now = exact_sides(code_l, code_r, env, callees)
        side = exact_side_at(cj, code_l, code_r, env, claim_side, callees)
        call_raised[0] = call_nan[0] = call_inf[0] = None
        compare_l, compare_r = (exact_now if exact_now is not None
                                else (lv, rv))
        # a claim writing a literal with more digits than a double
        # carries is decided on the number written wherever its sides
        # can be read exactly, whatever its float sides say: the parse
        # rounded the literal, and a float gap or a no value may rest on
        # that rounding alone
        ll_decided = None
        if long_literals and cj.tolerance is None:
            ll_decided = _exact_verdict(cj, code_l, code_r, env,
                                        *_exact_calls())
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
        if ll_decided is None and exact_now is None and call_inf[0] is None \
                and (holds_inf(lv) or holds_inf(rv)):
            # an infinity only the claim's own float arithmetic produced
            # from finite values (no call returned one) stands for a
            # value beyond every float: compared by its sign, or, where
            # the other side may lie past float range too, the point is
            # not evaluable and not counted
            read = _overflow_reading(code_l, code_r, env, (lv, rv),
                                     (cj.lhs, cj.rhs))
            if read is None:
                checked -= 1
                overflowed += 1
                if overflowed_at is None:
                    overflowed_at = _point_text(args)
                continue
            compare_l, compare_r = read
        # an overflowed side stands for a value at or past the overflow
        # threshold, a bound rather than a value: the relation is decided
        # by its sign alone, with no allowance
        overflow_read = (compare_l is not lv and exact_now is None) or \
            (compare_r is not rv and exact_now is None)
        ok = relation_within(compare_l, compare_r, cj.relation,
                             _exact_slack(cj) if overflow_read
                             else cj.tolerance,
                             0.0, side, exact_inequality=cj.tolerance is None)
        ll_false = ll_decided is False and ok is True
        if ll_decided is not None:
            ok = ll_decided
        elif long_literals and cj.tolerance is None and ok is not None \
                and _within_an_ulp(compare_l, compare_r):
            # no exact reading, and the float sides within one unit in
            # the last place, where the rounded literal could flip the
            # decision: no evidence either way, not counted
            checked -= 1
            inconclusive += 1
            continue
        hidden_by_float = exact_now is not None and ok is False and \
            relation_within(lv, rv, cj.relation, cj.tolerance, 0.0, side,
                            exact_inequality=cj.tolerance is None) is True
        roundoff_gap = None
        if ok is False and as_arrays \
                and cj.relation in ("==", "~=", "<=", ">="):
            # the draw disagrees by no more than the round-off its own
            # magnitudes produce (inputs moved by a few units in the
            # last place move the sides by as much), which enters the
            # absolute part of the allowance and is capped with it
            allowance = _linalg_eval.roundoff_allowance(
                lambda jenv: (eval(code_l, {"__builtins__": {}}, jenv),
                              eval(code_r, {"__builtins__": {}}, jenv)),
                env, [*array_names, *(p for p in kinds
                                      if isinstance(env.get(p), float))],
                (lv, rv), domain=cj_domain)
            call_raised[0] = call_nan[0] = call_inf[0] = None
            if allowance > 0 and relation_within(
                    compare_l, compare_r, cj.relation, cj.tolerance,
                    allowance, side, exact_inequality=cj.tolerance is None):
                ok = True
                roundoff_gap = _linalg_eval.largest_gap(lv, rv)
        # `within`: an `==` or `~=` pass beyond the allowance's absolute
        # floor, through its relative part or a draw's round-off;
        # `inside`: a pass of `==`, `<=` or `>=` the compared sides
        # satisfy only within the allowance, inside its floor or beyond
        within = (ok is True and cj.tolerance is None
                  and cj.relation in ("==", "~=")
                  and relation_within(compare_l, compare_r, cj.relation,
                                      ABSOLUTE, 0.0, side) is not True)
        inside = (ok is True and cj.tolerance is None
                  and cj.relation in ("==", "<=", ">=")
                  and relation_within(compare_l, compare_r, cj.relation,
                                      _exact_slack(cj), 0.0, side)
                  is not True)
        if ll_decided is not None:
            # decided on the number written already
            within = inside = False
        exactly_false = ll_false
        if within or inside:
            # a draw that passes only within a tolerance is decided in
            # exact arithmetic: false there falsifies, true there holds
            # with the gap printed; where it cannot be evaluated
            # exactly the pass is no evidence either way, inconclusive
            # and not counted
            exact_ok = _exact_verdict(cj, code_l, code_r, env,
                                      *_exact_calls())
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
            if exact_ok is None:
                checked -= 1
                inconclusive += 1
                continue
            if exact_ok is False:
                ok, exactly_false = False, True
            elif not within:
                pass
            elif roundoff_gap is not None:
                if roundoff_gap > roundoff_absorbed:
                    roundoff_absorbed, roundoff_at = roundoff_gap, _point_text(args)
            else:
                gap = (_linalg_eval.largest_gap(lv, rv) if as_arrays
                       else abs(lv - rv))
                if gap > relative_absorbed:
                    relative_absorbed, relative_at = gap, _point_text(args)
        if derive_falsifier and ok is True and cj.tolerance is not None \
                and not isinstance(cj.tolerance, ToleranceKind) \
                and relation_within(compare_l, compare_r, cj.relation,
                                    _exact_slack(cj), 0.0, side) is not True:
            # a declared tolerance binds the computation line only: on the
            # derive route a draw it alone admits is decided again on the
            # body read exactly, and false there falsifies the mathematics
            exact_ok = _exact_verdict(cj, code_l, code_r, env,
                                      *_exact_calls())
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
            if exact_ok is False:
                ok, exactly_false = False, True
        if ok is None:
            # structurally unanswerable on this route: an ordering over
            # values that do not order (a complex value), or two
            # matrices of mismatched shape. Not falsified, not a bad
            # sample; skip, as the derive route refuses the same.
            # Equality and closeness over complex values are answered.
            if is_complex_value(lv) or is_complex_value(rv):
                # the complex numbers have no order: the claim is not
                # well formed, on every route
                return Probe(cj.name, statement, "skipped:misspecified",
                             route=None,
                             note=note + (
                                 f"; ordering ({cj.relation}) over complex "
                                 f"values isn't meaningful "
                                 f"({type(lv).__name__} vs "
                                 f"{type(rv).__name__}), only equality "
                                 f"and closeness are"))
            else:
                why = (f"; {cj.relation} over {type(lv).__name__} vs "
                       f"{type(rv).__name__} values isn't meaningful as a "
                       f"single verdict (mismatched matrix shapes, or "
                       f"values that do not compare)")
            return Probe(cj.name, statement, "skipped", route="probe",
                         note=note + why)
        if ok and cj.tolerance is None:
            gap = ordering_shortfall(lv, rv, cj.relation)
            if gap > absorbed:
                absorbed, absorbed_at = gap, _point_text(args)
                measured = float_miss(lv, rv, cj.relation, None, 0.0, side)
                absorbed_allowance = (measured[1] if measured is not None
                                      else DEFAULT_TOLERANCE)
        if ok and roundoff_gap is None and cj.relation in ("==", "<=", ">="):
            measured = float_miss(compare_l, compare_r, cj.relation,
                                  cj.tolerance, 0.0, side)
            if measured is not None and measured[0] > passed_gap:
                passed_gap, passed_allowance = measured
                passed_at = _point_text(args)
        mathematics = None
        if not ok and not exactly_false and family is None:
            # the mathematics at the point: f run on the exact numbers
            # satisfying the claim makes this a miss of the computation;
            # violating it makes the claim false there. The calls these
            # readings make are not the draw's own
            made = list(f_call.calls)
            mathematics = _exact_verdict(cj, code_l, code_r, env,
                                         *_exact_calls())
            f_call.calls = made
            call_raised[0] = call_nan[0] = call_inf[0] = call_hole[0] = None
        # a witness names each `let` draw at the value the claim ran with;
        # a finding's prose reads it to three digits
        aux_part = ("; " + ", ".join(
            f"{a} = {_fmt_coordinate(env[a])}" if isinstance(env[a], (int, float))
            else f"{a} = {env[a]!r}" for a in aux) if aux else "")
        aux_words = ("; " + ", ".join(
            f"{a} = {env[a]:.3g}" if isinstance(env[a], (int, float))
            else f"{a} = {env[a]!r}" for a in aux) if aux else "")
        if not ok:
            if not exactly_false and mathematics is not False \
                    and family is None:
                # what the conditioning says about the miss: inherent in
                # the inputs' magnitudes, or the code's own loss; with
                # neither the mathematics at the point nor κ readable
                # (opaque code) the falsification stands on its own
                gap, reference = largest_miss(compare_l, compare_r, side)
                made = list(f_call.calls)
                # a library row is an axiom: its mathematics holds
                # the reduction reading of κ needs a computation known to
                # reduce its inputs: its mathematics settled (a trusted
                # row, f run exactly), or a reduction word on the claim
                # side it stands against
                from .gates import _returned_calls as returned_calls
                found = _conditioning.at_miss(
                    fn, facts, _called_point(f_call, facts, env, kinds), gap,
                    reference, cj_domain,
                    mathematics=True if corner_row else mathematics,
                    reduces=bool(corner_row or _conditioning.claim_reduces(cj)),
                    exact_at=(_exact_point_sides(code_l, code_r, env,
                                                 *_exact_calls())
                              if mathematics is True else None),
                    sides=(compare_l, compare_r),
                    calls=returned_calls(made, facts))
                f_call.calls = made
                if found["kappa"] is None and mathematics is None:
                    found = None
                if corner_row and found and found["inherent"] is True:
                    # a library definition row that loses only what its
                    # conditioning explains at this draw is not a wrong
                    # model: a finding about its computation
                    checked += 1
                    if conditioning_finding is None:
                        conditioning_finding = _conditioning.finding_words(
                            library_key_of(fn), _drawn_text(args), found)
                    call_raised[0] = call_nan[0] = call_inf[0] = None
                    call_hole[0] = None
                    continue
                if mathematics is True and found is not None and stands_in:
                    # the probe stands in for derive, and the claim holds
                    # here in exact arithmetic: the miss is the
                    # computation's, carried by the `[float]` line with its
                    # condition number, or noted when no computation line
                    # was asked for (where the probe is the computation
                    # line itself, the miss falsifies it below)
                    words = (found.get("words")
                             or "the float computation misses the result "
                                "beyond its precision")
                    if ctx.companion_mode == "spawn":
                        if computation_cx is None:
                            shown_l, shown_r = ((_linalg_eval.shown(lv),
                                                 _linalg_eval.shown(rv))
                                                if as_arrays else (lv, rv))
                            computation_cx = (f"{_point_text(args)}{aux_part}: "
                                              f"{_sides(shown_l, shown_r)}")
                            computation_note = words
                            computation_meta = {"mathema.conditioning": found}
                            ctx.companion_witness = dict(zip(kinds, args))
                    elif computation_finding is None:
                        computation_finding = (
                            f"{words} at {_point_text(args)}{aux_words}, where "
                            f"the claim holds in exact arithmetic: a finding "
                            f"about the computation")
                    call_raised[0] = call_nan[0] = call_inf[0] = None
                    call_hole[0] = None
                    continue
                miss_conditioning = found
            if derive_falsifier and not exactly_false \
                    and mathematics is True:
                # the exact reading holds here: on the derive route the
                # miss is the computation's, never a counterexample to the
                # mathematics
                checked += 1
                if computation_finding is None:
                    computation_finding = (
                        f"the float computation misses the claim at "
                        f"{_point_text(args)}{aux_part}, where the claim "
                        f"holds in exact arithmetic: a finding about the "
                        f"computation")
                call_raised[0] = call_nan[0] = call_inf[0] = None
                call_hole[0] = None
                continue
            _corrections.record_miss(lv, rv, dict(zip(kinds, args)))
            if as_arrays:
                lv, rv = _linalg_eval.shown(lv), _linalg_eval.shown(rv)
            cx = f"{_point_text(args)}{aux_part}: {_sides(lv, rv)}"
            if ll_false and not as_arrays:
                # the claim's long literal, read as written, decides
                cx += _as_written_words(cj, code_l, code_r, env,
                                        _exact_calls())
            elif exactly_false:
                cx += (", within the float tolerance but false here in "
                       "exact arithmetic")
            elif hidden_by_float:
                cx += (", equal in float but not with the claim's own side "
                       "read exactly")
            break
    rng = main_rng
    from ._sampling_plan import SamplingPlan, draws_identity
    from .probing import sources_of
    ctx.sampling_plan = SamplingPlan(
        draws=draws_identity(), seed=_RNG_SEED, stream=stream_seed,
        order=tuple(kinds),
        sources=sources_of(
            kinds, {p: sample_bound(p) for p in kinds}, critical_hints,
            held=literal_args, premise_drawn=set(premise_draws),
            runtime_names=runtime_names,
            holes={p: c.holes for p, c in containers.items()},
            firsts={p: lap.first_values()
                    for p, lap in (*missing_laps.items(), *language_laps.items())
                    if lap.first_values()},
            lengths=_premise_lengths(kinds, resolver, shape_lo, shape_hi)),
        pinned=(("recorded", len(pinned)),) if pinned else (),
        budget=budget, lap_floor=lap_floor, drawn=drawn_count,
        forced=forced_count, generated=drawn_count - forced_count,
        called=called_count,
        outcomes={"outside": dict(outside_by), "counted": checked,
                  "falsified": int(cx is not None), "undecided": undecided,
                  "inconclusive": inconclusive, "overflowed": overflowed,
                  "rounded": rounded,
                  "classified": executed_record.classified},
        words=main_rng.words)
    if corner_finding is not None:
        finding = (f"{library_key_of(fn)} gives no value at {corner_finding}, "
                   f"a magnitude corner where the exact value is finite: a "
                   f"finding about its computation; the row stands")
        note = f"{note}; {finding}".lstrip("; ")
        missing_meta = {**(missing_meta or {}),
                        "mathema.computation_finding": finding}  # type: ignore[dict-item]
    if conditioning_finding is not None:
        note = f"{note}; {conditioning_finding}".lstrip("; ")
        missing_meta = {**(missing_meta or {}),
                        "mathema.conditioning_finding": conditioning_finding}  # type: ignore[dict-item]
    if cx is not None and miss_conditioning is not None:
        note = f"{note}; {miss_conditioning['words']}".lstrip("; ")
        missing_meta = {**(missing_meta or {}),
                        "mathema.conditioning": miss_conditioning}  # type: ignore[dict-item]
    if computation_finding is not None:
        note = f"{note}; {computation_finding}".lstrip("; ")
        missing_meta = {**(missing_meta or {}),
                        "mathema.computation_finding": computation_finding}  # type: ignore[dict-item]
    if computation_cx is not None:
        from .gates import companion_name, companion_representation
        descriptor, _rep, rep_word = companion_representation(cj_domain, facts)
        ctx.companion = Probe(
            companion_name(cj.name, descriptor), statement, "falsified",
            route="probe", counterexample=computation_cx,
            note=(f"the {rep_word} computation of {cj.name} misses the result "
                  f"beyond its precision where the claim holds in exact "
                  f"arithmetic; {computation_note}" if computation_note else
                  f"the {rep_word} computation of {cj.name} gave no value "
                  f"where the claim holds in exact arithmetic"),
            meta=computation_meta)
    if checked > tallied:
        tally.add(dict(zip(kinds, args)))
    f_call.record(executed_record, dict(zip(kinds, args)))
    missing_meta = with_executed(missing_meta, executed_record) or {}
    if tally.meta():
        missing_meta = {**missing_meta, "mathema.drawn": tally.meta()}
    shrunk_meta: dict = {}
    if cx is not None and cx_stratum is None and assum_eval is None and not aux \
            and any(getattr(cj_domain.get(p), "base_type", None) == "L" for p in kinds):
        # a witness over a language is shrunk inside the language, as
        # the hazard families' witnesses are
        def outside_premise() -> bool:
            # a raise of f is outside a claim read where f is defined,
            # and outside one read over f's working domain
            raised = call_raised[0] == "f"
            call_raised[0] = None
            return raised and (ctx.assume_defined or ctx.exclude_own_guards)
        call_raised[0] = None
        found = _shrink_language_witness(
            cj, kinds, cj_domain, env, args, code_l, code_r, outside_premise)
        if found is not None:
            args, cx, steps = found
            shrunk_meta = {"mathema.witness_shrunk": {"steps": steps}}
            if steps:
                note = (f"{note}; the witness was shrunk inside the language "
                        f"in {steps} step{'s' if steps != 1 else ''}").lstrip("; ")
    probe_route = setup.earned_route(drew_critical)
    from ._timeout import FAST_TIMEOUT_SECONDS
    unread_words = _unread_side_words(unread_at, capped_at, undecided_at,
                                      FAST_TIMEOUT_SECONDS)
    if cx is not None and trial_unvalued is not None:
        return _premise_no_value_row(cj, statement, note, trial_unvalued,
                                     _point_text(args), checked - 1,
                                     missing_meta)
    if cx is not None and trial_cannot_apply is not None:
        note = (f"{note}; " + cannot_apply_words(
            trial_cannot_apply, _point_text(args))).lstrip("; ")
    if cx is not None:
        cx_words = _unread_side_words(unread_at, capped_at, None,
                                      FAST_TIMEOUT_SECONDS)
        return Probe(cj.name, statement, "falsified", n=checked, route=probe_route,
                     counterexample=cx,
                     note=(f"{note}; {cx_words}".lstrip("; ")
                           if cx_words else note), stratum=cx_stratum,
                     meta={"mathema.sampling": _sampling_shorthand(
                               sampled_kinds, cj_domain, checked, critical_hints,
                               truncated_hints, observed_lengths,
                               set(premise_draws), runtime_names, nested,
                               lap_floor, {p: c.holes for p, c in containers.items()}),
                          "mathema.confidence": _probe_density(risk, checked),
                          "mathema.counterexample_args": _yaml_safe_args(args),
                          **shrunk_meta, **missing_meta})
    if undecided:
        return Probe(cj.name, statement, "unknown", route="probe", n=checked,
                     note=(f"{note}; the claim's own side could not be "
                           f"evaluated at {undecided} draw"
                           f"{'s' if undecided != 1 else ''}, first at "
                           f"{undecided_at}"
                           + (f", and {unread_words}" if unread_words else "")
                           ).lstrip("; "),
                     meta={**missing_meta,
                           "mathema.claim_side_unknown": undecided_at})
    inconclusive_words = (
        f"{inconclusive} draw{'s' if inconclusive != 1 else ''} passed only "
        f"within the tolerance and could not be evaluated in exact "
        f"arithmetic, so {'they are' if inconclusive != 1 else 'it is'} "
        f"not counted")
    if overflowed:
        note = (f"{note}; {overflowed} draw{'s' if overflowed != 1 else ''} "
                f"where the claim's own arithmetic overflowed float64 and "
                f"the other side may lie past float range too, first at "
                f"{overflowed_at}, {'are' if overflowed != 1 else 'is'} "
                f"not counted").lstrip("; ")
    if rounded:
        note = (f"{note}; {rounded_why} at {rounded} draw"
                f"{'s' if rounded != 1 else ''}, first at {rounded_at}, so "
                f"{'they are' if rounded != 1 else 'it is'} not "
                f"counted").lstrip("; ")
    if checked == 0 and rounded and not inconclusive:
        return Probe(cj.name, statement, "unknown", route="probe",
                     note=note, meta=dict(missing_meta))
    if checked == 0 and inconclusive:
        return Probe(cj.name, statement, "unknown", route="probe",
                     note=f"{note}; {inconclusive_words}".lstrip("; "),
                     meta=dict(missing_meta))
    if checked == 0 and executed_record.classified and executed_record.first \
            and cj.relation == "raises":
        from ._missing_words import value_shown
        answered = [((p2, member), (value, output))
                    for (p2, member), (value, output, raised, _b)
                    in executed_record.first.items() if not raised]
        if answered:
            (p2, _member), (value, output) = answered[0]
            return Probe(cj.name, statement, "falsified", route="probe",
                         counterexample=f"{p2} = {value_shown(value)}",
                         # :draft
                         note=(f"{note}; at {p2} = {value_shown(value)} f returned "
                               f"{value_shown(output)} instead of raising "
                               f"{cj.rhs}").lstrip("; "),
                         meta={**missing_meta, "mathema.witness_executed": True})
    if checked == 0 and executed_record.classified and executed_record.first:
        # every point executed was a missing input the code raised at or
        # answered with a missing value: nothing left to compare
        from ._missing_words import unknown_reason
        said = unknown_reason(executed_record.first, f"{cj.relation} {cj.rhs}",
                              {p for p in kinds if _lists_sentinel(cj_domain.get(p))})
        return Probe(cj.name, statement, "unknown", route="probe",
                     note=f"{note}; {said}".lstrip("; "),
                     meta={**missing_meta, "mathema.missing_unknown": True})
    if undefined_points:
        # a point where both sides have no value decides nothing, and the
        # claim is not shown to hold there
        return Probe(cj.name, statement, "unknown", n=checked, route="probe",
                     note=(f"{note}; at {'; '.join(undefined_points[:3])} "  # :draft
                           f"both sides have no value, so the claim is "
                           f"undecided there").lstrip("; "))
    if checked == 0:
        why = ("; no sampled point satisfied the assuming clause"
               if assum_eval is not None else "; no evaluable inputs")
        return Probe(cj.name, statement, "skipped", route="probe",
                     note=note + why)
    if absorbed > 0:
        note = (f"{note}; " + passed_within_words(
            cj.relation, absorbed, absorbed_at, absorbed_allowance)
                ).lstrip("; ")
    if roundoff_absorbed > 0:
        note = (f"{note}; differs by {roundoff_absorbed:.3g} at "
                f"{roundoff_at}, within the round-off of that draw's "
                f"magnitudes").lstrip("; ")
    if relative_absorbed > 0:
        note = (f"{note}; differs by {relative_absorbed:.3g} at "
                f"{relative_at}, within the tolerance ({DEFAULT_TOLERANCE:g} "
                f"plus {_declared_rel_tol(cj):g} times the larger side), and "
                f"holds there in exact arithmetic").lstrip("; ")
    if passed_gap > 0 and not (absorbed or roundoff_absorbed
                               or relative_absorbed):
        note = (f"{note}; " + passed_within_words(
            cj.relation, passed_gap, passed_at, passed_allowance,
            cj.tolerance)).lstrip("; ")
    if inconclusive:
        note = f"{note}; {inconclusive_words}".lstrip("; ")
    return Probe(cj.name, statement, "holds", n=checked, route=probe_route, note=note,
                 meta={"mathema.sampling": _sampling_shorthand(
                           sampled_kinds, cj_domain, checked, critical_hints,
                           truncated_hints, observed_lengths,
                           set(premise_draws), runtime_names, nested,
                           lap_floor, {p: c.holes for p, c in containers.items()}),
                      "mathema.confidence": _probe_density(risk, checked),
                      **missing_meta})



# namespace-friendly alias: mathema.claims.check(fn, [...])
check = check_conjectures

EVIDENCE_LADDER = (
    # a proof: from the lifted body, from the function's structure
    # (`examine`), over every point of a finite region (brute force),
    # and a mathematics-only proof with no float companion
    ("derive", "examine", "derive:brute_force", "derive:math_only"),
    ("derive:extensive",),
    # every point of a finite region run in float64, some point with no
    # exact value: nothing untried, a difference below the stated delta
    # unseen
    ("derive:brute_force:within_float64",),
    # A reserved, not-yet-built "numerical" evidence tier belongs here,
    # between derive:extensive and the informed-probing rung below,
    # a real numerical-methods engine (finite-difference/bisection with
    # error bounds, not just a probe:algorithmic sample) would be
    # stronger than sampling but still short of a symbolic proof. Named
    # here so the slot isn't accidentally claimed by something smaller
    # first.
    ("probe:semi_analytical", "probe:algorithmic", "probe:minimal_example",
     "probe:counterfactual"),
    # a compendium definition row (`axiom`) is trusted testimony, as
    # strong as a plain holds and never stronger; a proof over the real
    # points whose listed missing value was run at sampled points of the
    # other parameters is a sampled holds  # :draft
    ("probe", "probe:lifted_numeric", "axiom", "derive:listed_value_sampled"),
    ("documented",),
    ("declared",),
)
# Route/intent-provenance strength, strongest first. `derive`/
# `derive:extensive`/`probe:semi_analytical`/`probe:algorithmic`/
# `probe` are Probe.route values (record-schema.md, claim-anatomy.md's
# "evidence route"); `documented`/`declared` are record-schema.md's
# intent-provenance classes ("Where intent comes from"), included on
# the same scale since both answer "how much should a reader trust
# this." Each element is a tuple of one or more routes tied at that
# rank. `probe:semi_analytical` (critical-point-informed sampling),
# `probe:algorithmic` (a family-provided technique, e.g. pairwise
# monotonicity), `probe:minimal_example` (fuzzing with shrinking) and
# `probe:counterfactual` (a policy row decided by refilling) are all
# "informed rather than blind" probing, from different information
# sources, none stronger than another. `probe:lifted_numeric` is
# sampling of a numerically lifted body, level with `probe`. A
# definition row's `axiom` route ranks with trusted testimony, level
# with `probe`: a definition is trusted, not adjudicated.
#
# This ranks *how a positive verdict was reached*, not how much to
# trust a `falsified` verdict: a claim proven true by derive is
# stronger evidence than one merely holding under probing, but a
# falsification is not weaker just because it came from probe rather
# than derive, a corroborated counterexample (probing.py's own seeded
# sampler, or symbolic._proof_support._corroborate_disproof for the
# derive route) is equally definitive either way. `evidence_rank` below
# is for comparing routes, not for judging a falsified/skipped verdict.


def evidence_rank(route_or_class: str) -> int:
    """Intent:
        Position of a route (or intent-provenance class) in
        EVIDENCE_LADDER. Lower is stronger; two routes in the same
        rung tie.

    Notes:
        A `:fallback`/`:extensive`/`:semi_analytical`/`:algorithmic`
        suffix beyond the base route it modifies does not necessarily
        create a new rung: `probe` and `probe:fallback` rank the same
        (a route="best" claim that fell back to probing is exactly as
        strong as an ordinary route="probe" claim, it just tried
        derive first and reports why it fell back), but a suffix can
        also name a genuinely stronger rung of its own, as
        `probe:algorithmic`/`probe:semi_analytical` do here. An unlisted
        `derive:<mechanism>` (a language strategy's) ranks as the
        default path ranks a wider mechanism, with `derive:extensive`;
        `derive:language` (no mechanism named) ranks with `derive`. A value
        this ladder doesn't recognize at all (a custom route from a
        different verification technique, per record-schema.md's "Open
        for extension") ranks last, weaker than every known value,
        never stronger. A definition row's `axiom` ranks with trusted
        testimony, level with `probe`.
    """
    base, _, sub = route_or_class.partition(":")
    candidates = [route_or_class]
    if base == "derive" and sub and sub not in ("language", "domain_split"):
        # a language strategy's `derive:<mechanism>`: ranked as the
        # default path ranks a wider mechanism, derive:extensive
        candidates.append("derive:extensive")
    candidates.append(base)
    for candidate in candidates:
        for rank, rung in enumerate(EVIDENCE_LADDER):
            if candidate in rung:
                return rank
    return len(EVIDENCE_LADDER)
