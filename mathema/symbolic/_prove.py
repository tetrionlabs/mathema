# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The top-level derive-route dispatcher: `try_prove()`/`try_prove_raises()`,
and `_law_to_sympy()`, the claim-law-expression-to-sympy walker
(`f(...)` substitution, `d`/`lim`/`integrate`/`Sum`/`Prod`, dataclass/
dict field access, tuple/array indexing) against an ordinary `Lifted`
result. `try_prove()` tries `lift()`, then domain-conditioned branch
pruning, then falls back through the fold/dot/sum clusters in turn,
each already tried its own `lift_X()` internally, so this only reaches
into `.fold`/`.dot`/`.sum` for their own `try_prove_X()` entry points,
never their lifters directly (the one exception: a cheap `lift_fold()`
boolean check, to decide whether the fold or the more general sum
fallback applies).
"""
from __future__ import annotations

import ast
import contextlib
import contextvars
from dataclasses import dataclass, field, replace

import sympy
from fractions import Fraction

from .._math_vocab import (_BINOPS, _D_AT_SENTINEL, _MATH_ATTRS, _PV_FUNC,
                           _SYMPY_FUNCS, _call_name)
from ..grammar import is_reserved
from .. import _exits, families
from ..finite_sets import is_opaque_eligible
from ._base import (
    Lifted, NotSymbolic, _SymbolicArray, _bind_params, _display_value,
    _exact_numeric_literal, _literal_int_index, _unmodified_params,
    _unsupported_call_message, lift,
)
from ._conditioned import (_affine_locals, _explain_branch, _literal_value,
                           lift_conditioned, lift_piecewise)
from ..domain import InvalidDomain, render_domain_bound, split_bound_at
from ._dot import try_prove_dot
from ._fold import lift_fold, try_prove_fold
from ._proof_support import (
    ProofResult, _domain_assumptions, _free_names, _humanize, _prove_relation,
    _prove_relation_case_split, _quantifier_clause,
)
from ._sum import try_prove_sum
from ..runtime_types import SEQUENCE_KINDS
from .._signatures import callable_signature

# private aux-dict key carrying {name: Lifted} for a claim's bound
# auxiliary functions; a dunder so it can never collide with a law's
# own free-variable names (those are rejected at validation)
_AUX_FUNCS_KEY = "__aux_funcs__"

_LIM_NOTE_KEY = "__mathema_lim_note__"


def _one_sided_lim_rescue(inner, var_sym, point, direction, aux, node):
    """Intent:
        The two-sided finite-point limit failed or came back undefined:
        when exactly one side yields a real, defined limit and the
        other leaves the reals (the Lorentz-gamma shape, where the
        function's own domain ends at the point), the valid side IS
        the honest reading, adopt it, and record the resolved
        direction in aux so the verdict's sketch states it explicitly.
        None when neither or both sides are real-valid (a genuine
        two-sided disagreement stays a decline).
    """
    from .._timeout import _with_timeout, lowering_cap
    if direction != "+-" or not getattr(point, "is_number", False) \
            or point.is_infinite:
        return None
    sides = {}
    for d in ("-", "+"):
        try:
            sides[d] = _with_timeout(
                lambda d=d: sympy.limit(inner, var_sym, point, dir=d),
                lowering_cap())
        except TimeoutError:
            raise
        except Exception:
            sides[d] = None

    def _real_valid(v):
        if v is None or v is sympy.zoo or v.has(sympy.zoo, sympy.nan):
            return False
        if v.has(sympy.I):
            return False
        return v.is_extended_real is not False

    valid = {d: v for d, v in sides.items() if _real_valid(v)}
    if len(valid) != 1:
        return None
    (d, v), = valid.items()
    aux[_LIM_NOTE_KEY] = (
        f"lim at {point} resolved one-sided from "
        f"{'below' if d == '-' else 'above'} ({var_sym} -> {point}{d}): "
        f"the other side leaves the reals")
    return v




_KINKS_KEY = "__mathema_kinks__"


def _near_sign(g, eps) -> "int | None":
    """The sign of `g` for every small enough positive `eps`: -1, 0 or
    1, or None when it cannot be settled."""
    from .._timeout import _with_timeout, lowering_cap
    if g.has(sympy.Piecewise):
        return None
    try:
        value = _with_timeout(lambda: sympy.limit(sympy.sign(g), eps, 0,
                                                  dir="+"),
                              lowering_cap())
    except TimeoutError:
        raise
    except Exception:
        return None
    if value in (-1, 0, 1):
        return int(value)
    return None


def _near_truth(cond, eps) -> "bool | None":
    """Whether a branch condition holds for every small enough
    positive `eps` (True), for none of them (False), or neither is
    settled (None)."""
    if cond is sympy.true or cond is sympy.false:
        return bool(cond)
    if isinstance(cond, (sympy.And, sympy.Or)):
        parts = [_near_truth(a, eps) for a in cond.args]
        if isinstance(cond, sympy.And):
            if any(p is False for p in parts):
                return False
            return True if all(p is True for p in parts) else None
        if any(p is True for p in parts):
            return True
        return False if all(p is False for p in parts) else None
    if isinstance(cond, sympy.Not):
        inner = _near_truth(cond.args[0], eps)
        return None if inner is None else not inner
    if not isinstance(cond, sympy.core.relational.Relational):
        return None
    sign = _near_sign(cond.lhs - cond.rhs, eps)
    if sign is None:
        return None
    return {sympy.Gt: sign > 0, sympy.Ge: sign >= 0, sympy.Lt: sign < 0,
            sympy.Le: sign <= 0, sympy.Eq: sign == 0,
            sympy.Ne: sign != 0}.get(type(cond))


def _branch_limit(inner, var_sym, point, direction: str):
    """Intent:
        The one-sided limit of an expression holding a `Piecewise` in
        `var_sym`, with each branch chosen by where the approach
        actually runs: `var_sym = point + eps` from above, `point -
        eps` from below, `1/eps` towards `oo`, all with `eps -> 0+`.
        None when a branch condition cannot be settled near the point.

    Notes:
        sympy's own `limit` of a Piecewise evaluates the branch that
        holds AT the point, so a jump there reads as either side's
        value regardless of the direction asked for.
    """
    from .._timeout import _with_timeout, lowering_cap
    eps = sympy.Dummy("eps", positive=True)
    if point is sympy.oo:
        approach = 1 / eps
    elif point is sympy.S.NegativeInfinity:
        approach = -1 / eps
    else:
        approach = point + eps if direction == "+" else point - eps
    near = inner.subs(var_sym, approach)
    undecided = []

    def choose(pw):
        for value, cond in pw.args:
            truth = _near_truth(cond, eps)
            if truth is True:
                return value
            if truth is None:
                undecided.append(cond)
                return pw
        undecided.append(pw)
        return pw

    near = near.replace(lambda e: isinstance(e, sympy.Piecewise), choose)
    if undecided or near.has(sympy.Piecewise):
        return None
    return _with_timeout(lambda: sympy.limit(near, eps, 0, dir="+"),
                         lowering_cap())


def _branch_aware_limit(inner, var_sym, point, direction: str, node):
    """`sympy.limit`, except that a Piecewise in the limit variable goes
    through `_branch_limit`, side by side for a two-sided limit (the
    sides must agree). Raises NotSymbolic when the limit does not
    exist or cannot be settled."""
    if point.is_infinite:
        sides = ["+"]
    else:
        sides = ["+", "-"] if direction == "+-" else [direction]
    values = []
    for d in sides:
        try:
            value = _branch_limit(inner, var_sym, point, d)
        except TimeoutError as e:
            raise NotSymbolic(f"the limit computation exceeded the wall "
                              f"clock: {ast.unparse(node)!r}") from e
        except Exception:
            value = None
        if value is None or value is sympy.zoo or value.has(sympy.nan):
            raise NotSymbolic(f"could not settle the branch the limit "
                              f"approaches through: {ast.unparse(node)!r}")
        values.append(value)
    if len(values) == 2 and sympy.simplify(values[0] - values[1]) != 0:
        raise NotSymbolic(
            f"the two-sided limit does not exist (left and right limits "
            f"differ, {values[1]} and {values[0]}; state a one-sided "
            f"point, e.g. 0+ or 0-, to claim one side): "
            f"{ast.unparse(node)!r}")
    return values[0]


def _kink_loci(expr, var_syms) -> list:
    """Intent:
        Where `expr` may fail to be differentiable in `var_syms`: one
        condition per non-smooth node (the zero of an `Abs`/`sign`/
        `Heaviside` argument, the tie of a `Max`/`Min`, the boundary of
        a Piecewise condition, the whole-number points of a floor,
        ceiling or remainder), each an equality over the parameters.
    """
    wanted = set(var_syms)
    loci: list = []

    def touches(e) -> bool:
        return bool(getattr(e, "free_symbols", set()) & wanted)

    for node in sympy.preorder_traversal(expr):
        if isinstance(node, (sympy.Abs, sympy.sign, sympy.Heaviside)):
            if touches(node.args[0]):
                loci.append(sympy.Eq(node.args[0], 0))
        elif isinstance(node, (sympy.Max, sympy.Min)):
            if touches(node):
                args = list(node.args)
                loci.extend(sympy.Eq(a - b, 0) for i, a in enumerate(args)
                            for b in args[i + 1:])
        elif isinstance(node, sympy.Piecewise):
            for _value, cond in node.args:
                for rel in cond.atoms(sympy.core.relational.Relational):
                    if touches(rel):
                        loci.append(sympy.Eq(rel.lhs - rel.rhs, 0))
        elif isinstance(node, (sympy.floor, sympy.ceiling, sympy.frac)):
            if touches(node.args[0]):
                loci.append(sympy.Eq(sympy.frac(node.args[0]), 0))
        elif isinstance(node, sympy.Mod):
            if touches(node):
                loci.append(sympy.Eq(sympy.frac(node.args[0] / node.args[1]), 0))
    return loci


def _derivative_at(inner, var_syms, subs, node):
    """Intent:
        `d(inner, var)` at the point `subs`, for an `inner` with
        non-smooth nodes: the symbolic derivative where the point is
        clear of every kink, else the one-sided difference quotients,
        which must agree. Raises NotSymbolic where the derivative does
        not exist or cannot be settled.
    """
    loci = _kink_loci(inner, var_syms)
    at_loci = [locus.lhs.subs(subs, simultaneous=True) for locus in loci]
    if all(v.is_number and v != 0 for v in at_loci):
        return sympy.diff(inner, *var_syms).subs(subs, simultaneous=True)
    if len(var_syms) != 1 or var_syms[0] not in subs:
        raise NotSymbolic(f"not differentiable at the evaluation point, or "
                          f"it cannot be settled there: {ast.unparse(node)!r}")
    var = var_syms[0]
    point = subs[var]
    h = sympy.Dummy("h", real=True)
    at_point = inner.subs(subs, simultaneous=True)
    moved = inner.subs({**subs, var: point + h}, simultaneous=True)
    quotient = (moved - at_point) / h
    values = []
    for d in ("+", "-"):
        try:
            value = _branch_limit(quotient, h, sympy.Integer(0), d)
        except TimeoutError:
            raise
        except Exception:
            value = None
        if value is None or not value.is_finite:
            raise NotSymbolic(f"not differentiable at the evaluation point "
                              f"(a one-sided difference quotient has no "
                              f"finite limit): {ast.unparse(node)!r}")
        values.append(value)
    if sympy.simplify(values[0] - values[1]) != 0:
        raise NotSymbolic(f"not differentiable at the evaluation point (the "
                          f"one-sided derivatives are {values[1]} and "
                          f"{values[0]}): {ast.unparse(node)!r}")
    return values[0]


def _call_arguments(node: ast.Call, name: str, sig_params) -> list:
    """Intent:
        `(parameter, argument node)` for each parameter of a lifted
        function the claim calls, positional arguments in order and
        keyword arguments by the parameter they name.

    Raises:
        NotSymbolic: an argument is missing, extra, passed twice, or
            names a parameter the lift does not have.
    """
    params = list(sig_params)
    if len(node.args) > len(params):
        raise NotSymbolic(f"{name}() called with {len(node.args)} positional "
                          f"args, expected at most {len(params)}")
    given = dict(zip(params, node.args))
    for k in node.keywords:
        if k.arg is None or k.arg not in params or k.arg in given:
            raise NotSymbolic(f"{name}() keyword {k.arg}= does not name a "
                              f"parameter left to fill: {ast.unparse(node)!r}")
        given[k.arg] = k.value
    if len(given) != len(params):
        raise NotSymbolic(f"{name}() called with {len(given)} args, expected "
                          f"{len(params)}")
    return [(p, given[p]) for p in params]


def _law_to_sympy(node: ast.AST, lifted: Lifted, param_names: set, aux: dict):
    """Convert one claim-law expression node to sympy. `f(...)` calls
    substitute into the lifted body at the given (positional) arguments;
    any free name that isn't a parameter is an auxiliary real variable,
    same convention as conjecture.py's probe-route evaluator.

    `d(<expr>, var[, var2, ...])` is the one other special form: a partial
    derivative of `<expr>` (itself any law-expression, recursively parsed)
    with respect to the named parameter(s); `d(f(t, x), t)` is dV/dt,
    `d(f(t, x), x, x)` is the second partial d^2V/dx^2, `d(f(t, x), t, x)`
    the mixed partial. This single primitive is what turns ordinary
    equality/inequality claims into calculus claims (monotonicity via
    `d(f(x), x) >= 0`) and PDE claims (`d(f(t,x), t) == d(f(t,x), x, x)`,
    the heat equation) without any new relation grammar; a PDE is just an
    algebraic identity over partial derivatives, checked the same way
    every other derive-route claim is. The same primitive also covers
    Itô's-lemma coefficient matching for a claimed SDE drift/diffusion:
    true stochastic-process reasoning is out of reach here, but "does
    this claimed closed-form drift equal what Ito's lemma implies for
    this V" reduces to an
    ordinary equality claim over `d(...)` terms and free (aux) drift/
    diffusion symbols, ordinary machinery, not a new stochastic engine.

    `lim(<expr>, var, point)` (point a constant or `oo`/`-oo`) and
    `integrate(<expr>, var)` / `integrate(<expr>, var, lo, hi)` follow the
    same pattern: a special call form, `<expr>` recursively parsed like
    any other law expression, handed straight to sympy. `lim` raises
    NotSymbolic on a nonexistent limit (sympy's zoo/nan) rather than
    quietly returning nonsense."""
    if isinstance(node, ast.Expression):
        return _law_to_sympy(node.body, lifted, param_names, aux)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, bool) and isinstance(node.value, (int, float, complex)):
            return _exact_numeric_literal(node.value)
        if lifted.opaque is not None and is_opaque_eligible(node.value):
            # registers into the *same* registry the function body
            # itself used, see Lifted's own docstring, so
            # `f(x) == "positive"` compares against the identical
            # symbol a `return "positive"` in the body would have
            # produced, not an unrelated fresh one.
            return lifted.opaque.register(node.value)
        raise NotSymbolic(f"non-numeric constant {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in param_names:
            return lifted.params[node.id]
        if is_reserved(node.id):
            raise NotSymbolic(f"{node.id!r} is reserved for its call form "
                              f"({node.id}(...)), not usable as a plain variable")
        if lifted.aggregate.get(node.id):
            raise NotSymbolic(
                f"{node.id!r} bundles multiple fields "
                f"({', '.join(lifted.aggregate[node.id])}), reference its "
                f"own fields directly ({node.id}.<field> or "
                f"{node.id}['<key>']), a bare {node.id!r} has no single "
                f"scalar value")
        if node.id in _MATH_ATTRS:
            return _MATH_ATTRS[node.id]
        return aux.setdefault(node.id, sympy.Symbol(node.id, real=True))
    if isinstance(node, ast.Attribute):
        # a dataclass-typed parameter's own field (`cfg.a`); see
        # _bind_params/Lifted's docstring. Only ever a composite-keyed
        # lookup into lifted.params, never a math constant here (that's
        # _MATH_ATTRS, handled via bare-name lookups in _expr_to_sympy's
        # body-lifting, not in claim-law text).
        if isinstance(node.value, ast.Name):
            composite = f"{node.value.id}.{node.attr}"
            if composite in lifted.params:
                return lifted.params[composite]
        raise NotSymbolic(f"unsupported attribute {ast.unparse(node)!r}")
    if isinstance(node, ast.Tuple):
        # a tuple literal in claim text (`f(x) == (a, b)`), compared
        # elementwise against a tuple-valued `f(...)`, see Lifted's
        # docstring and try_prove's tuple dispatch.
        return tuple(_law_to_sympy(e, lifted, param_names, aux) for e in node.elts)
    if isinstance(node, ast.Subscript):
        # a named-dict-style field (`params["a"]`), same composite-key
        # convention as the Attribute case above, just spelled with
        # subscript syntax (see _bind_params). Checked before the tuple-
        # index path since a string key is never a valid tuple index.
        if isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            composite = f"{node.value.id}.{node.slice.value}"
            if composite in lifted.params:
                return lifted.params[composite]
            raise NotSymbolic(f"unknown dict key {ast.unparse(node)!r}; this "
                              "key was never referenced in the function body, "
                              "so no symbol exists for it")
        value = _law_to_sympy(node.value, lifted, param_names, aux)
        if isinstance(value, _SymbolicArray):
            # f(...)[i] against an array-valued f (see _SymbolicArray),
            # either a literal int (a boundary claim, `f(...)[0] == ...`)
            # or a bare name, bound as a fresh aux real variable exactly
            # like lim(...)'s own bound variable above, substituted for
            # this array's own index. Either way the result is an
            # ordinary sympy.Expr from here on, nothing downstream
            # needs to know a _SymbolicArray was ever involved.
            idx = _literal_int_index(node.slice)
            if idx is not None:
                # numpy's reading of a literal index: a negative one
                # counts from the end, and one outside the array has no
                # element (the call raises IndexError), so the element
                # is NaN wherever the position falls outside
                position = sympy.Integer(idx) if idx >= 0 \
                    else value.length + idx
                inside = sympy.And(position >= 0, position < value.length)
                return sympy.Piecewise(
                    (value.expr.subs(value.index, position), inside),
                    (sympy.nan, True))
            if isinstance(node.slice, ast.Name):
                idx_sym = aux.setdefault(node.slice.id, sympy.Symbol(node.slice.id, real=True))
                return value.expr.subs(value.index, idx_sym)
            raise NotSymbolic(f"array index must be a literal int or a bare "
                              f"name: {ast.unparse(node)!r}")
        if not isinstance(value, tuple):
            raise NotSymbolic(f"subscript on a non-tuple-valued expression: "
                              f"{ast.unparse(node)!r}")
        idx = _literal_int_index(node.slice)
        if idx is None or not (-len(value) <= idx < len(value)):
            raise NotSymbolic(f"tuple index out of range or not a literal "
                              f"int: {ast.unparse(node)!r}")
        return value[idx]
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.Not):
            v = _law_to_sympy(node.operand, lifted, param_names, aux)
            if isinstance(v, tuple):
                raise NotSymbolic(f"cannot use a tuple value in a unary "
                                  f"operation: {ast.unparse(node)!r}")
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            raise NotSymbolic(
                f"unsupported unary op in {ast.unparse(node)!r}")
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise NotSymbolic(f"unsupported operator in {ast.unparse(node)!r}")
        left = _law_to_sympy(node.left, lifted, param_names, aux)
        right = _law_to_sympy(node.right, lifted, param_names, aux)
        if isinstance(left, tuple) or isinstance(right, tuple):
            raise NotSymbolic(f"cannot use a tuple value in an arithmetic "
                              f"operation: {ast.unparse(node)!r}")
        return op(left, right)
    if isinstance(node, ast.Call):
        if node.keywords and not (
                _call_name(node) == "f"
                or _call_name(node) in (aux.get(_AUX_FUNCS_KEY) or {})):
            # only a function the claim names takes keywords, bound to
            # its parameters by `_call_arguments`
            raise NotSymbolic(f"keyword arguments not supported: {ast.unparse(node)!r}")
        if isinstance(node.func, ast.Name) and node.func.id == "d":
            if len(node.args) < 2:
                raise NotSymbolic(
                    f"d(...) needs an expression and at least one variable "
                    f"to differentiate with respect to: {ast.unparse(node)!r}")
            inner = _law_to_sympy(node.args[0], lifted, param_names, aux)
            rest = node.args[1:]
            # grammar.py's `_expand_d_at` rewrites `d(...)@{v=val, ...}`
            # (an evaluation-bar, "differentiate, then substitute") into
            # this same call with a private `__at__` sentinel name
            # separating the differentiation variables from the trailing
            # (var, value) substitution pairs, never user-facing, only
            # that expansion ever produces it.
            at_idx = next((i for i, a in enumerate(rest)
                          if isinstance(a, ast.Name) and a.id == _D_AT_SENTINEL), None)
            diff_args = rest[:at_idx] if at_idx is not None else rest
            if not diff_args:
                raise NotSymbolic(
                    f"d(...) needs at least one variable to differentiate "
                    f"with respect to: {ast.unparse(node)!r}")
            var_syms = []
            for a in diff_args:
                if not (isinstance(a, ast.Name) and a.id in param_names):
                    raise NotSymbolic(
                        f"d(...) can only differentiate with respect to a "
                        f"parameter name: {ast.unparse(node)!r}")
                var_syms.append(lifted.params[a.id])
            derivative = sympy.diff(inner, *var_syms)
            if at_idx is None:
                aux.setdefault(_KINKS_KEY, []).extend(
                    _kink_loci(inner, var_syms))
                return derivative
            sub_args = rest[at_idx + 1:]
            if not sub_args or len(sub_args) % 2 != 0:
                raise NotSymbolic(
                    f"d(...)'s evaluation point needs (var, value) pairs: "
                    f"{ast.unparse(node)!r}")
            subs = {}
            for i in range(0, len(sub_args), 2):
                var_node, val_node = sub_args[i], sub_args[i + 1]
                if not (isinstance(var_node, ast.Name) and var_node.id in param_names):
                    raise NotSymbolic(
                        f"d(...)'s evaluation point can only substitute a "
                        f"parameter name: {ast.unparse(node)!r}")
                subs[lifted.params[var_node.id]] = _law_to_sympy(val_node, lifted, param_names, aux)
            if _kink_loci(inner, var_syms):
                return _derivative_at(inner, var_syms, subs, node)
            return derivative.subs(subs, simultaneous=True)
        if isinstance(node.func, ast.Name) and node.func.id == "lim":
            if len(node.args) not in (3, 4):
                raise NotSymbolic(
                    f"lim(...) needs (expr, var, point) or "
                    f"(expr, var, point, '+'/'-'): {ast.unparse(node)!r}")
            direction = None
            if len(node.args) == 4:
                d_node = node.args[3]
                if not (isinstance(d_node, ast.Constant)
                        and d_node.value in ("+", "-")):
                    raise NotSymbolic(
                        f"lim(...)'s direction must be '+' or '-': "
                        f"{ast.unparse(node)!r}")
                direction = d_node.value
            var_node = node.args[1]
            if not isinstance(var_node, ast.Name):
                raise NotSymbolic(
                    f"lim(...)'s variable must be a bare name: "
                    f"{ast.unparse(node)!r}")
            # the limit variable need not be one of the function's own
            # parameters, e.g. a power-signal claim's outer
            # lim(integrate(f(t)^2, t, -T, T) / (2*T), T, oo) binds T
            # fresh, only inside the nested integrate. Registered in aux
            # (like Sum/Prod's index) *before* lifting `inner`, so a free
            # occurrence of the same name there resolves to this same
            # symbol rather than a separately-created duplicate.
            var_sym = (lifted.params[var_node.id] if var_node.id in param_names
                      else aux.setdefault(var_node.id, sympy.Symbol(var_node.id, real=True)))
            inner = _law_to_sympy(node.args[0], lifted, param_names, aux)
            point = _law_to_sympy(node.args[2], lifted, param_names, aux)
            if inner.has(sympy.Integral):
                # a nested integrate(...) arrives deferred (see the
                # integrate branch below); the limit computation needs
                # the closed form, so evaluate it here, an integral
                # sympy can't close leaves the limit unliftable, which
                # the NotSymbolic below reports.
                from .._timeout import _with_timeout, lowering_cap
                try:
                    inner = _with_timeout(lambda: inner.doit(deep=True),
                                          lowering_cap())
                except TimeoutError as e:
                    raise NotSymbolic(f"evaluating the integral inside "
                                      f"lim(...) exceeded the wall clock: "
                                      f"{ast.unparse(node)!r}") from e
                except Exception as e:
                    raise NotSymbolic(f"could not evaluate the integral inside "
                                      f"lim(...): {ast.unparse(node)!r}") from e
            if direction is None:
                # no explicit direction: at an infinite point direction
                # is meaningless (sympy's default applies); at a finite
                # point the honest reading is the TWO-SIDED limit,
                # unless the variable's own domain assumptions place it
                # entirely on one side of the point, in which case the
                # limit is taken from inside the domain (x in [0.1, 10]
                # approaching 0 means from the right)
                if point.is_infinite:
                    direction = "+"
                elif (var_sym.is_nonnegative and point.is_number
                        and point.is_nonpositive):
                    direction = "+"
                elif (var_sym.is_nonpositive and point.is_number
                        and point.is_nonnegative):
                    direction = "-"
                else:
                    direction = "+-"
            if any(var_sym in pw.free_symbols
                   for pw in inner.atoms(sympy.Piecewise)):
                return _branch_aware_limit(inner, var_sym, point, direction,
                                           node)
            from .._timeout import _with_timeout, lowering_cap
            try:
                result = _with_timeout(
                    lambda: sympy.limit(inner, var_sym, point, dir=direction),
                    lowering_cap())
            except TimeoutError as e:
                raise NotSymbolic(
                    f"the limit computation exceeded the wall clock: "
                    f"{ast.unparse(node)!r}") from e
            except Exception as first:
                # rescue: sympy's limit internals can fail on a form a
                # light rewrite fixes (a free-symbolic power base, an
                # uncancelled ratio), retry on reduced forms before
                # declaring the claim unliftable
                result = None
                for reducer in (sympy.cancel, sympy.together, sympy.simplify):
                    try:
                        result = _with_timeout(
                            lambda r=reducer: sympy.limit(r(inner), var_sym,
                                                          point, dir=direction),
                            lowering_cap())
                        break
                    except Exception:
                        continue
                if result is None:
                    result = _one_sided_lim_rescue(inner, var_sym, point,
                                                   direction, aux, node)
                if result is None:
                    if (isinstance(first, ValueError)
                            and "does not exist" in str(first)):
                        raise NotSymbolic(
                            f"the two-sided limit does not exist (left and "
                            f"right limits differ; state a one-sided point, "
                            f"e.g. 0+ or 0-, to claim one side): "
                            f"{ast.unparse(node)!r}") from first
                    raise NotSymbolic(
                        f"sympy could not evaluate this limit "
                        f"({type(first).__name__}): "
                        f"{ast.unparse(node)!r}") from first
            if result is sympy.zoo or result.has(sympy.nan) \
                    or result.has(sympy.I):
                rescued = _one_sided_lim_rescue(inner, var_sym, point,
                                                direction, aux, node)
                if rescued is None:
                    raise NotSymbolic(f"limit does not exist: {ast.unparse(node)!r}")
                result = rescued
            return result
        if isinstance(node.func, ast.Name) and node.func.id == "cauchy_pv":
            if len(node.args) != 1 or not (
                    isinstance(node.args[0], ast.Call)
                    and isinstance(node.args[0].func, ast.Name)
                    and node.args[0].func.id == "integrate"):
                raise NotSymbolic(
                    f"P.V.(...) takes exactly one definite integrate(...) form: "
                    f"{ast.unparse(node)!r}")
            inner = _law_to_sympy(node.args[0], lifted, param_names, aux)
            if not isinstance(inner, sympy.Integral):
                raise NotSymbolic(
                    f"P.V.(...) needs a definite integral (with bounds), not an "
                    f"antiderivative: {ast.unparse(node)!r}")
            return _PV_FUNC(inner)
        if isinstance(node.func, ast.Name) and node.func.id == "integrate":
            nargs = len(node.args)
            if nargs == 2:
                inner = _law_to_sympy(node.args[0], lifted, param_names, aux)
                var_node = node.args[1]
                if not (isinstance(var_node, ast.Name) and var_node.id in param_names):
                    raise NotSymbolic(
                        f"integrate(...)'s variable must be a parameter name: "
                        f"{ast.unparse(node)!r}")
                from .._timeout import _with_timeout, lowering_cap
                try:
                    return _with_timeout(
                        lambda: sympy.integrate(inner, lifted.params[var_node.id]),
                        lowering_cap())
                except TimeoutError as e:
                    raise NotSymbolic(
                        f"the antiderivative computation exceeded the wall "
                        f"clock: {ast.unparse(node)!r}") from e
            if nargs < 4 or (nargs - 1) % 3 != 0:
                raise NotSymbolic(
                    f"integrate(...) needs (expr, var), (expr, var, lo, hi), "
                    f"or (expr, var, lo, hi, var2, lo2, hi2, ...): "
                    f"{ast.unparse(node)!r}")
            inner = _law_to_sympy(node.args[0], lifted, param_names, aux)
            # sympy's own integrate() natively accepts multiple (var, lo,
            # hi) tuples and evaluates them as nested integration in the
            # order given, grammar.py's own bracket-free multivariable
            # sugar (`integral f(x,y) dx|_b^a dy|_b2^a2`) already
            # produces exactly this flat, repeating-triple shape, so no
            # manual nesting is needed here.
            rest = node.args[1:]
            triples = []
            for k in range(0, len(rest), 3):
                var_node, lo_node, hi_node = rest[k], rest[k + 1], rest[k + 2]
                if not isinstance(var_node, ast.Name):
                    raise NotSymbolic(
                        f"integrate(...)'s variable must be a bare name: "
                        f"{ast.unparse(node)!r}")
                # a definite integral's variable is bound, so it need
                # not be one of the function's own parameters, a dummy
                # (`integrate(1/(a + b*cos(theta)), theta, 0, 2*pi)`)
                # registers in aux exactly like lim's variable above,
                # before the inner expression lifts, so free occurrences
                # there resolve to this same symbol.
                var_sym = (lifted.params[var_node.id] if var_node.id in param_names
                          else aux.setdefault(var_node.id,
                                              sympy.Symbol(var_node.id, real=True)))
                lo = _law_to_sympy(lo_node, lifted, param_names, aux)
                hi = _law_to_sympy(hi_node, lifted, param_names, aux)
                triples.append((var_sym, lo, hi))
            # deferred, not evaluated here: the decision procedure
            # evaluates under its wall-clock cap, and the residue
            # machinery needs the true Integral object, an eager
            # sympy.integrate() would hand it only sympy's answer,
            # which is known to be wrong for some discontinuous-
            # antiderivative shapes.
            return sympy.Integral(inner, *triples)
        if isinstance(node.func, ast.Name) and node.func.id in ("Sum", "Prod"):
            if len(node.args) != 4:
                raise NotSymbolic(
                    f"{node.func.id}(...) needs exactly (expr, var, lo, hi): "
                    f"{ast.unparse(node)!r}")
            var_node = node.args[1]
            if not isinstance(var_node, ast.Name):
                raise NotSymbolic(
                    f"{node.func.id}(...)'s index must be a bare name: "
                    f"{ast.unparse(node)!r}")
            # the index is a bound integer variable, registered in aux
            # rather than looked up in lifted.params. Its scope is the
            # summand only: there it shadows a parameter of the same
            # name (`Sum(f(i), i, 1, n)` for `def f(i)` sums over the
            # index, the parameter is not free in the summand), while
            # the bounds are read in the enclosing scope.
            var_sym = aux.setdefault(var_node.id, sympy.Symbol(var_node.id, integer=True))
            inner = _law_to_sympy(node.args[0], lifted,
                                  set(param_names) - {var_node.id}, aux)
            lo = _law_to_sympy(node.args[2], lifted, param_names, aux)
            hi = _law_to_sympy(node.args[3], lifted, param_names, aux)
            op = sympy.summation if node.func.id == "Sum" else sympy.product
            # sympy's symbolic summation can recurse without bound (its
            # hypergeometric evaluator on a factorial-ratio summand ran
            # 150s+ live), cap the lowering like the limit/integrate
            # sites, and keep the unevaluated Sum on a timeout so the
            # claim declines honestly instead of hanging
            from .._timeout import _with_timeout, lowering_cap
            try:
                return _with_timeout(lambda: op(inner, (var_sym, lo, hi)),
                                     lowering_cap())
            except (TimeoutError, RecursionError):
                cls = sympy.Sum if node.func.id == "Sum" else sympy.Product
                return cls(inner, (var_sym, lo, hi))
        if isinstance(node.func, ast.Name) and node.func.id == "f":
            # positional over the *real signature* (sig_params), not
            # lifted.params, an aggregate-typed parameter (dataclass/
            # named-dict, see _bind_params) expands into several entries
            # in lifted.params for one actual positional slot, so arg
            # count/order must track sig_params, never len(lifted.params).
            subs = {}
            for sig_p, arg_node in _call_arguments(node, "f", lifted.sig_params):
                keys = lifted.aggregate.get(sig_p)
                if keys:
                    # cannot substitute a *different* value for a bundled
                    # parameter; there's no way to spell "a different
                    # Config instance" in this grammar. Only referencing
                    # it as itself (so its own field symbols are exactly
                    # the free variables the claim's law can use, e.g.
                    # `cfg.a`) is supported.
                    if not (isinstance(arg_node, ast.Name) and arg_node.id == sig_p):
                        raise NotSymbolic(
                            f"cannot substitute a different value for "
                            f"{sig_p!r}; it bundles multiple fields "
                            f"({', '.join(keys)}); only a bare {sig_p!r} "
                            f"(referencing its own fields directly) is "
                            f"supported: {ast.unparse(node)!r}")
                    continue
                val = _law_to_sympy(arg_node, lifted, param_names, aux)
                subs[lifted.params[sig_p]] = val

            def _subs_one(e):
                if isinstance(e, _SymbolicArray):
                    return _SymbolicArray(e.expr.subs(subs, simultaneous=True), e.index,
                                          e.length.subs(subs, simultaneous=True))
                return e.subs(subs, simultaneous=True)

            if isinstance(lifted.expr, tuple):
                return tuple(_subs_one(e) for e in lifted.expr)
            return _subs_one(lifted.expr)
        name = _call_name(node)
        if name in _SYMPY_FUNCS:
            return _SYMPY_FUNCS[name](*[_law_to_sympy(a, lifted, param_names, aux)
                                        for a in node.args])
        bound = (aux.get(_AUX_FUNCS_KEY) or {}).get(name)
        if bound is not None:
            # a claim-bound auxiliary function (g, budget_line, ...):
            # substitute into ITS lifted body at the given positional
            # arguments, each argument parsed against the claim's own
            # context, the same mechanism as the f(...) branch above,
            # aimed at a different lifted target.
            if any(bound.aggregate.get(p) for p in bound.sig_params):
                raise NotSymbolic(
                    f"{name!r} has a dataclass/dict-bundled parameter, "
                    f"not supported for a bound function in claim text")
            subs = {}
            for sig_p, arg_node in _call_arguments(node, name, bound.sig_params):
                val = _law_to_sympy(arg_node, lifted, param_names, aux)
                if isinstance(val, (tuple, _SymbolicArray)):
                    raise NotSymbolic(
                        f"cannot pass a tuple- or array-valued expression "
                        f"as an argument: {ast.unparse(node)!r}")
                subs[bound.params[sig_p]] = val
            if isinstance(bound.expr, tuple):
                return tuple(e.subs(subs, simultaneous=True) for e in bound.expr)
            if isinstance(bound.expr, _SymbolicArray):
                raise NotSymbolic(
                    f"{name!r} returns an array, not supported for a "
                    f"bound function in claim text")
            return bound.expr.subs(subs, simultaneous=True)
        if name in ("sum", "prod"):
            # lowercase sum/prod is only ever the probe route's sequence
            # aggregate (conjecture.py's _SAFE_FUNCS); it's not
            # registered here at all, on any arity, so a claim reaching
            # this branch is far more likely to be a typo'd Sum/Prod
            # (the derive-route indexed form) than a genuine attempt to
            # symbolically sum a sequence.
            want = "Sum" if name == "sum" else "Prod"
            raise NotSymbolic(
                f"{name!r} is not available on the derive route; did you "
                f"mean {want}(expr, var, lo, hi)? {ast.unparse(node)!r}")
        raise NotSymbolic(
            f"{_unsupported_call_message(node)}, not a known math "
            f"function; a function of that name defined in f's module or "
            f"the calling scope binds automatically, or bind one "
            f"explicitly with funcs={{{name!r}: <function>}}")
    if isinstance(node, (ast.Compare, ast.BoolOp)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
        # a truth-valued law expression (`f(mi, chance) == (mi <=
        # chance)`): lowered to the 0/1 indicator of the condition,
        # mirroring what the body lift does for `return mi <= chance`,
        # so a boolean function and the boolean law it satisfies meet
        # as the same Piecewise shape. Sides recurse through this
        # function, so `f(a) <= f(b)` inside the condition substitutes
        # the lifted body like any other law expression.
        from ._base import _SYMPY_RELOPS

        def cond_of(n: ast.AST):
            if isinstance(n, ast.BoolOp):
                parts = [cond_of(v) for v in n.values]
                return (sympy.And(*parts) if isinstance(n.op, ast.And)
                        else sympy.Or(*parts))
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
                return sympy.Not(cond_of(n.operand))
            if isinstance(n, ast.Compare) and len(n.ops) == 1:
                relop = _SYMPY_RELOPS.get(type(n.ops[0]))
                if relop is not None:
                    return relop(
                        _law_to_sympy(n.left, lifted, param_names, aux),
                        _law_to_sympy(n.comparators[0], lifted,
                                      param_names, aux))
            raise NotSymbolic(f"unsupported condition inside a "
                              f"truth-valued law expression: "
                              f"{ast.unparse(n)!r}")
        return sympy.Piecewise((sympy.Integer(1), cond_of(node)),
                               (sympy.Integer(0), True))
    raise NotSymbolic(f"unsupported syntax {ast.unparse(node)!r}")


def _branch_pruning_sketch(fn, facts) -> str | None:
    """A specific reason `lift_conditioned()` failed for `fn`, one clause
    per `ast.If` reachable in its body, reuses the exact same
    diagnosis `mathema audit --deriv-report` already computes
    (`_explain_branch()`, `inventory.derivability_report()`'s own data
    source) so a *live claim's* own failure sketch names the real
    reason (a condition shape branch-pruning doesn't recognize at all,
    vs. a recognized shape whose declared domain just isn't specific
    enough for the parameters it names) instead of one generic
    catch-all every unliftable branchy function got before this. `None`
    when there's genuinely nothing branch-specific to say, no branch
    at all, no source, or (matching `lift_conditioned()`'s own gate
    exactly) a loop or recursion is ALSO present, in which case the
    real blocker may not be the branch shape at all and the generic
    composite message stays honest instead of pointing at the wrong
    cause."""
    if not facts.branch_count or facts.tree is None or facts.loops or facts.recursion:
        return None
    unmodified = _unmodified_params(facts.tree, set(facts.params))
    params, _aggregate = _bind_params(fn, facts)
    affine_locals = _affine_locals(facts.tree, unmodified, params)
    clauses = []
    for node in ast.walk(facts.tree):
        if isinstance(node, ast.If):
            info = _explain_branch(node.test, unmodified, affine_locals, params)
            cond = ast.unparse(node.test)
            if info["kind"] == "resolvable":
                clauses.append(f"line {node.lineno} ({cond!r}) needs a domain "
                               f"specific enough for {', '.join(info['needs_domain_for'])}")
            else:
                clauses.append(f"line {node.lineno} ({cond!r}): {info['reason']}")
    return "; ".join(clauses) if clauses else None


def _try_case_split(lhs, rhs, relation: str, domain: dict, bound_context,
                    params: dict, opaque=None, extensive: bool = False) -> "ProofResult | None":
    """Intent:
        Fallback retry for an undecided proof: find a pole/stationary/
        domain-transition point in lhs - rhs and re-attempt
        _prove_relation on each side of it.

    Notes:
        Only reached when the ordinary single-context attempt already
        returned undecided, never a first attempt. Excludes inflection
        points: no validated case adds decidability. Wall-clock capped
        (1s, 15s when extensive), matching probing.py's own two-tier
        cap. Degrades to None on any failure, leaving the original
        undecided result as it was.
    """
    try:
        from .. import diagnostics
        from .._timeout import (EXTENSIVE_TIMEOUT_SECONDS,
                                FAST_TIMEOUT_SECONDS, _with_timeout)
        timeout = EXTENSIVE_TIMEOUT_SECONDS if extensive else FAST_TIMEOUT_SECONDS
        points = _with_timeout(
            lambda: diagnostics._critical_points_over_expr(lhs - rhs), timeout)
    except TimeoutError:
        raise
    except Exception:
        return None
    free = _free_names(lhs) | _free_names(rhs)
    by_var: dict[str, list] = {}
    kind_by_var: dict[str, str] = {}
    for p in points:
        if p["kind"] not in ("pole", "stationary", "domain_transition") or p["variable"] not in free:
            continue
        try:
            v = float(sympy.sympify(p["at"]).evalf())
        except TimeoutError:
            raise
        except Exception:
            continue
        if v != v or abs(v) == float("inf"):
            continue
        by_var.setdefault(p["variable"], []).append(v)
        kind_by_var.setdefault(p["variable"], p["kind"])
    for var, split_points in by_var.items():
        result = _prove_relation_case_split(lhs, rhs, relation, domain, bound_context,
                                            params, var, split_points, kind_by_var[var],
                                            opaque=opaque, extensive=extensive)
        if result is not None:
            return result
    return None


def _augment_domain_from_calls(fn, facts, lhs_src: str, rhs_src: str,
                               domain: dict) -> "dict | None":
    """Intent:
        A widened domain for parameters the claim leaves unbound but
        its own calls constrain: the hull of every argument passed at
        an unbound slot, unioned across calls; `f(a, a)` gives the
        second slot the first parameter's range.

    Notes:
        `None` when nothing augments (no unbound slot, or a hull that
        can't be computed). Only ever ADDS bounds for absent keys;
        declared bounds are never touched.
    """
    from ._base import _bind_params
    from ._proof_support import _interval_bounds
    from ..domain import Interval

    sig_params = list(facts.params)
    missing = [p for p in sig_params if p not in domain]
    if not missing:
        return None
    params, _aggregate = _bind_params(fn, facts)
    ext_params = dict(params)
    for name in domain:
        if name not in ext_params:
            ext_params[name] = sympy.Symbol(name, real=True)
    from ._base import _expr_to_sympy
    hulls: dict = {}
    for src in (lhs_src, rhs_src):
        if not src:
            continue
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return None
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            for p, arg in zip(sig_params, node.args):
                if p not in missing:
                    continue
                if arg is None:
                    return None
                try:
                    arg_expr = _expr_to_sympy(arg, dict(ext_params))
                except NotSymbolic:
                    return None
                if isinstance(arg_expr, tuple):
                    return None
                hull = _interval_bounds(arg_expr, domain, ext_params)
                if hull is None:
                    return None
                lo = hull.min if isinstance(hull, sympy.AccumBounds) else hull
                hi = hull.max if isinstance(hull, sympy.AccumBounds) else hull
                if p in hulls:
                    old_lo, old_hi = hulls[p]
                    lo = sympy.Min(old_lo, lo)
                    hi = sympy.Max(old_hi, hi)
                hulls[p] = (lo, hi)
    if not hulls:
        return None
    augmented = dict(domain)
    for p, (lo, hi) in hulls.items():
        augmented[p] = Interval(lo, hi)
    return augmented
def _recurrence_domain_gate(lhs_src: str, rhs_src: str, rec,
                            domain: dict) -> "tuple[ProofResult | None, bool]":
    """Intent:
        The soundness gate for a recurrence closed form, which is exact
        only at integer arguments: the recursed parameter's declared
        domain must be an integer subset, every argument the claim
        passes to `f` must be provably integer-valued under it, and the
        runtime recursion depth the domain's top demands must fit the
        interpreter's stack: the closed form settles the mathematics,
        but the computation still recurses one frame per step, and a
        call whose depth exceeds `sys.getrecursionlimit()` raises
        RecursionError however true the formula is.

    Notes:
        Returns `(verdict, closed_only)`. `verdict` is None when the
        gate passes; otherwise an undecided ProofResult whose sketch
        names the exact repair (declare the domain `subset Z`), never a
        guess at non-integer behavior, the runtime recursion on a
        non-integer walks a different lattice than the closed form
        entirely. `closed_only` is True when every call argument
        provably stays at or above the closed form's first valid index,
        so the bare closed form can substitute in place of the full
        piecewise object (which keeps boundary-branch conditions out of
        expressions the deciders then can't settle).
    """
    from ._base import _expr_to_sympy
    from ._proof_support import _interval_bounds, _verified_sign

    (param,) = rec.sig_params
    bound = domain.get(param)
    if getattr(bound, "base_type", "R") not in ("Z", "N"):
        return ProofResult(
            "undecided",
            sketch=f"f is recursive and its closed form is only valid at "
                   f"integer arguments, declare {param}'s domain as an "
                   f"integer subset (e.g. `for {param} in [0, 20] subset Z, "
                   f"...`) to decide this claim"), False
    info = rec.recurrence or {}
    if info:
        import sys
        from ..domain import bound_to_sympy_set
        limit = sys.getrecursionlimit()
        budget = limit // 2   # headroom for frames already on the stack
        try:
            hi = bound_to_sympy_set(bound).sup
            hi_val = float(hi) if getattr(hi, "is_finite", False) else None
        except TimeoutError:
            raise
        except Exception:
            hi_val = None
        min_shift, top = info["min_shift"], info["top"]
        depth = None if hi_val is None else (hi_val - top) / min_shift
        if depth is None or depth > budget:
            safe_hi = top + budget * min_shift
            at = f"{param} = {int(hi_val)}" if hi_val is not None \
                else f"large {param}"
            return ProofResult(
                "undecided",
                sketch=f"the recurrence closed form settles the mathematics, "
                       f"but the computation recurses about one stack "
                       f"frame per index step: at {at} it needs "
                       f"~{'unbounded' if depth is None else int(depth)} "
                       f"frames against an interpreter recursion limit of "
                       f"{limit}, so the call raises RecursionError inside "
                       f"this domain, narrow the domain (about "
                       f"{param} <= {safe_hi} is safe here), rewrite the "
                       f"function iteratively, or state the machine limit "
                       f"as its own raises(...) claim",
                meta={"mathema.recursion_depth": {
                    "param": param, "safe_bound": safe_hi,
                    "top": None if hi_val is None else int(hi_val)}}), False
    n_sym = rec.params[param]
    valid_from = info.get("valid_from")
    closed_only = valid_from is not None
    for src in (lhs_src, rhs_src):
        if not src:
            continue
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return None, False
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            for arg in node.args:
                try:
                    arg_expr = _expr_to_sympy(arg, {param: n_sym})
                except NotSymbolic:
                    return ProofResult(
                        "undecided",
                        sketch="a call argument in this claim isn't "
                               "expressible over the recursed parameter, so "
                               "the recurrence closed form can't be applied"), False
                if isinstance(arg_expr, tuple) or arg_expr.is_integer is not True:
                    return ProofResult(
                        "undecided",
                        sketch=f"the call argument `{ast.unparse(arg)}` isn't "
                               f"provably integer-valued, and f's recurrence "
                               f"closed form is only exact at integers"), False
                if closed_only:
                    hull = _interval_bounds(
                        arg_expr - sympy.Integer(valid_from), domain,
                        {param: n_sym})
                    if hull is None:
                        closed_only = False
                    else:
                        lo = hull.min if isinstance(hull, sympy.AccumBounds) \
                            else hull
                        if _verified_sign(lo) not in (0, 1):
                            closed_only = False
    return None, closed_only


from ._base import NEGATED_REL as _NEGATED_REL  # noqa: E402


@dataclass
class _AssumptionContext:
    """Intent:
        The algebraic content of a claim's `assuming` clause, in the
        two shapes the guard machinery consumes: `gaps` holds
        (expr, strict) pairs meaning expr >= 0 (or > 0 when strict)
        everywhere the claim quantifies, `nonzero` holds expressions
        assumed != 0.

    Notes:
        Injected into the guard adjudication below rather than read
        from shared state, so the same rules serve an explicit
        `assuming` clause, the negated-guard assumptions of
        `is_defined(f)`, and (empty) the unassuming default.
    """
    gaps: list = field(default_factory=list)
    nonzero: list = field(default_factory=list)

    def excludes_guard(self, cond, domain: dict, params: dict) -> bool:
        """Intent:
            True when the assumed region provably avoids the guard
            region, so the guard can never fire inside the quantified
            domain. Sound rules only: G >= gap >= 0 kills `G < 0`;
            strict positivity kills `G <= 0` and `G == 0`; an equality
            guard whose factored product is nonzero factor-by-factor
            (each matching an assumed-nonzero or strictly-positive
            expression) never fires either.
        """
        from ._proof_support import _interval_bounds, _verified_sign
        if not isinstance(cond, (sympy.Lt, sympy.Le, sympy.Eq)):
            return False
        big_g = cond.lhs - cond.rhs
        for gap, strict in self.gaps:
            # note: hull of (G - gap) >= 0 means G >= gap everywhere,
            # and gap >= 0 is assumed, so G >= 0 follows
            try:
                hull = _interval_bounds(big_g - gap, domain, params)
            except TimeoutError:
                raise
            except Exception:
                hull = None
            if hull is None:
                continue
            lo = hull.min if isinstance(hull, sympy.AccumBounds) else hull
            lo_sign = _verified_sign(lo)
            if lo_sign not in (0, 1):
                continue
            if isinstance(cond, sympy.Lt):
                return True
            if lo_sign == 1 or strict:
                return True
        if isinstance(cond, sympy.Eq):
            try:
                factors = sympy.Mul.make_args(sympy.factor(big_g))
            except TimeoutError:
                raise
            except Exception:
                factors = (big_g,)
            if all(self._factor_nonzero(fct) for fct in factors):
                return True
        return False

    def _factor_nonzero(self, factor) -> bool:
        if factor.is_number:
            return bool(factor != 0)
        candidates = list(self.nonzero) + [gap for gap, strict in self.gaps
                                           if strict]
        for expr in candidates:
            try:
                if sympy.simplify(factor - expr) == 0 \
                        or sympy.simplify(factor + expr) == 0:
                    return True
            except TimeoutError:
                raise
            except Exception:
                continue
        return False

    def admits_point(self, at: dict) -> bool:
        """Intent:
            Does this exact candidate point satisfy every assumed
            conjunct? A witness must live inside the assumed region or
            it witnesses nothing.
        """
        for gap, strict in self.gaps:
            try:
                v = complex(gap.subs(at).evalf())
            except TimeoutError:
                raise
            except Exception:
                return False
            if abs(v.imag) > 1e-12 or v.real < 0 or (strict and v.real == 0):
                return False
        for nz in self.nonzero:
            try:
                if abs(complex(nz.subs(at).evalf())) < 1e-12:
                    return False
            except TimeoutError:
                raise
            except Exception:
                return False
        return True


def _binding_operator_exempt_calls(tree) -> set:
    """Intent:
        id()s of every call sitting under a variable-binding operator
        (lim/integrate/Sum/Prod/cauchy_pv) whose arguments mention that
        operator's own bound variable: those calls don't quantify over
        the claim's domain pointwise, `lim(f(x), x, oo)` never
        evaluates f at x = 0 however wide x's domain is, so the
        pointwise raise-region reading must not touch them.
    """
    exempt: set = set()

    def visit(node, bound_names):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname in ("lim", "integrate", "Sum", "Prod", "cauchy_pv") \
                    and len(node.args) >= 2 \
                    and isinstance(node.args[1], ast.Name):
                bound_names = bound_names | {node.args[1].id}
            elif bound_names:
                arg_names = {n.id for a in node.args
                             for n in ast.walk(a)
                             if isinstance(n, ast.Name)}
                if arg_names & bound_names:
                    exempt.add(id(node))
        for child in ast.iter_child_nodes(node):
            visit(child, bound_names)

    visit(tree, frozenset())
    return exempt


def _evaluation_points(tree, lifted, param_names: set, aux: dict) -> dict:
    """Intent:
        For every call nested inside a `d(...)` evaluated at a point
        (`d(<expr>, <vars>, __at__, v, val, ...)`, the expansion of
        `@{v=val, ...}`), the substitution that point fixes: id() of
        the call node -> {parameter symbol: value}. Inner points win
        over outer ones on the same parameter.

    Notes:
        A call outside any evaluation point is absent from the map. A
        pair whose value doesn't convert is left out, so that
        parameter stays free.
    """
    points: dict = {}

    def visit(node, fixed):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "d" and node.args:
                rest = node.args[1:]
                at_idx = next((i for i, a in enumerate(rest)
                               if isinstance(a, ast.Name)
                               and a.id == _D_AT_SENTINEL), None)
                if at_idx is not None:
                    pairs = rest[at_idx + 1:]
                    inner = dict(fixed)
                    for i in range(0, len(pairs) - 1, 2):
                        var_node, val_node = pairs[i], pairs[i + 1]
                        if not (isinstance(var_node, ast.Name)
                                and var_node.id in param_names):
                            continue
                        try:
                            inner[lifted.params[var_node.id]] = \
                                _law_to_sympy(val_node, lifted,
                                              param_names, aux)
                        except TimeoutError:
                            raise
                        except Exception:
                            continue
                    visit(node.args[0], inner)
                    for child in rest:
                        visit(child, fixed)
                    return
            if fixed:
                points[id(node)] = dict(fixed)
        for child in ast.iter_child_nodes(node):
            visit(child, fixed)

    visit(tree, {})
    return points


def _call_guard_conditions(lhs_src: str, rhs_src: str, lifted,
                           guards: list, bound_funcs: dict | None = None,
                           aux_guards: dict | None = None) -> "list | None":
    """Intent:
        Every raise-guard condition, substituted with the arguments of
        every claim call it applies to: f's guards at each f(...) call,
        a bound function's guards at each of ITS calls. The single
        source both the raise-region verdict and `is_defined(f)`'s
        assumption builder walk; one reading of which guard fires
        where, never two.

    Notes:
        Entries are (condition, exception name, call text, target
        name, substituted argument expressions, evaluation point), the
        argument expressions feed witness corroboration, which
        executes the real call at a candidate witness. A call inside
        `d(...)@{v=val}` has v fixed at val in its arguments, so a
        guard is read only where the claim evaluates the call; the
        last entry is that {symbol: value} map (empty elsewhere).
        `None` declines the whole analysis (an unparseable law, a
        tuple-valued argument), the caller MUST treat that as
        unexcludable (undecided), never as "no guards".
    """
    param_names = set(lifted.params)
    aux: dict = {_AUX_FUNCS_KEY: bound_funcs} if bound_funcs else {}
    out: list = []
    for src in (lhs_src, rhs_src):
        if not src:
            continue
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return None
        exempt = _binding_operator_exempt_calls(tree)
        try:
            at_points = _evaluation_points(tree, lifted, param_names, aux)
        except TimeoutError:
            raise
        except Exception:
            return None
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)):
                continue
            name = node.func.id
            if name == "f":
                target, target_guards = lifted, guards
            elif aux_guards and name in aux_guards \
                    and bound_funcs and name in bound_funcs:
                target, target_guards = bound_funcs[name], aux_guards[name]
            else:
                continue
            if id(node) in exempt or not target_guards:
                continue
            fixed = at_points.get(id(node), {})
            # a bundled parameter (self, a dataclass) passed under its
            # own name keeps its field symbols, shared with the claim's
            # by name, so it needs no substitution
            aggregate = getattr(target, "aggregate", None) or {}
            shared = {i for i, (p, a) in enumerate(zip(target.sig_params,
                                                       node.args))
                      if aggregate.get(p) is not None
                      and isinstance(a, ast.Name) and a.id == p}
            try:
                args = [None if i in shared
                        else _law_to_sympy(a, lifted, param_names, aux)
                        for i, a in enumerate(node.args)]
                if fixed:
                    args = [a if a is None or isinstance(a, (tuple, _SymbolicArray))
                            else sympy.sympify(a).subs(fixed,
                                                       simultaneous=True)
                            for a in args]
            except TimeoutError:
                raise
            except Exception:
                return None
            subs = {}
            for i, (p, arg) in enumerate(zip(target.sig_params, args)):
                if i in shared:
                    continue
                sym = target.params.get(p)
                if sym is None or isinstance(arg, (tuple, _SymbolicArray)):
                    return None
                subs[sym] = arg
            for cond, exc in target_guards:
                try:
                    out.append((cond.subs(subs, simultaneous=True), exc,
                                ast.unparse(node), name, list(args),
                                fixed))
                except TimeoutError:
                    raise
                except Exception:
                    return None
    return out


def _extended_params(lifted_params: dict, sub_conds: list) -> dict:
    """Intent:
        The full name -> symbol map the guard conditions range over:
        the claim's real parameters plus every other free symbol (a
        let-declared free variable, an aux name) under its own name,
        so a `let py be [0.5, 20]` bound confines py's guard exactly
        like a parameter's bound confines the parameter's.
    """
    ext = dict(lifted_params)
    known = set(ext.values())
    for cond, *_rest in sub_conds:
        for sym in cond.free_symbols:
            if sym not in known:
                ext[str(sym)] = sym
                known.add(sym)
    return ext


def _witness_candidates(ext_params: dict, domain: dict) -> "tuple | None":
    """Intent:
        Exact candidate witness points over the declared box: the
        midpoint, then the all-low and all-high corners; an unbounded
        name, or one ranging over C, sits at 1. Returns (points, base)
        or None when a bound's endpoints can't be read at all.
    """
    from ._proof_support import _exact_endpoint
    from ..domain import bound_to_sympy_set

    base: dict = {}
    ranges: dict = {}
    for name, sym in ext_params.items():
        bound = domain.get(name)
        if bound is None:
            base[sym] = sympy.Integer(1)
            continue
        try:
            sset = bound_to_sympy_set(bound)
            if sset == sympy.S.Complexes:
                # the plane has no endpoints: like an unbounded name
                base[sym] = sympy.Integer(1)
                continue
            lo, hi = _exact_endpoint(sset.inf), _exact_endpoint(sset.sup)
        except TimeoutError:
            raise
        except Exception:
            return None
        if not (getattr(lo, "is_finite", False)
                and getattr(hi, "is_finite", False)):
            base[sym] = sympy.Integer(1)
            continue
        base[sym] = (lo + hi) / 2
        ranges[sym] = (lo, hi)
    points = [base]
    for pick in (0, 1):
        alt = dict(base)
        for sym, (lo, hi) in ranges.items():
            alt[sym] = (lo, hi)[pick]
        points.append(alt)
    return points, base


def _point_in_domain(at: dict, ext_params: dict, domain: dict) -> bool:
    """Intent:
        Exact membership of a candidate point, exclusions and open
        endpoints included: a domain spelled [-1, 1] minus {1} never
        contains r = 1, so a guard holding only there is no witness.
    """
    from ..domain import domain_contains
    for name, sym in ext_params.items():
        bound = domain.get(name)
        if bound is None or sym not in at:
            continue
        try:
            value = float(sympy.Float(at[sym]))
            if value.is_integer():
                value = int(value)
        except TimeoutError:
            raise
        except Exception:
            continue
        if not domain_contains(value, bound):
            return False
    return True


def _find_guard_witness(cond, points: list, base: dict, ext_params: dict,
                        domain: dict, assumptions: "_AssumptionContext"):
    """Intent:
        An exact in-domain, assumption-admitted point where the guard
        condition holds, candidate points first, then a solved
        one-symbol region intersected with that symbol's own bound, then
        for a conjunction over several symbols each conjunct over one
        symbol solved the same way on top of the base point.
    """
    for at in points:
        if not assumptions.admits_point(at) \
                or not _point_in_domain(at, ext_params, domain):
            continue
        try:
            hit = sympy.simplify(cond.subs(at))
        except TimeoutError:
            raise
        except Exception:
            continue
        if hit is sympy.true:
            return at
    if len(cond.free_symbols) == 1:
        (sym,) = cond.free_symbols
        name = next((n for n, s in ext_params.items() if s == sym), None)
        point = _solved_witness(cond, sym,
                                domain.get(name) if name else None)
        if point is not None:
            candidate = dict(base)
            candidate[sym] = point
            if assumptions.admits_point(candidate) \
                    and _point_in_domain(candidate, ext_params, domain):
                return candidate
    if isinstance(cond, sympy.And) and len(cond.free_symbols) > 1:
        candidate = dict(base)
        for part in cond.args:
            if len(part.free_symbols) != 1:
                continue
            (sym,) = part.free_symbols
            try:
                holds = sympy.simplify(part.subs(candidate)) is sympy.true
            except TimeoutError:
                raise
            except Exception:
                continue
            if holds:
                continue
            name = next((n for n, s in ext_params.items() if s == sym), None)
            point = _solved_witness(part, sym,
                                    domain.get(name) if name else None)
            if point is not None:
                candidate[sym] = point
        try:
            hit = sympy.simplify(cond.subs(candidate)) is sympy.true
        except TimeoutError:
            raise
        except Exception:
            hit = False
        if hit and assumptions.admits_point(candidate) \
                and _point_in_domain(candidate, ext_params, domain):
            return candidate
    return None


def _defined_assumptions(sub_conds: list) -> "tuple[list, list, list]":
    """Intent:
        The negation of each substituted raise region, in the shapes
        the decision machinery consumes: nonnegative gaps
        ((expr, strict) meaning expr >= 0 / > 0), assumed-nonzero
        expressions, and Q predicates for ask()'s context.

    Notes:
        A guard whose condition isn't a plain relational contributes
        nothing, `assuming is_defined(f)` still excludes its region
        (that is what the quantifier MEANS), the proof machinery just
        gains no algebraic handle from it.
    """
    gaps: list = []
    nonzero: list = []
    preds: list = []
    for cond in sub_conds:
        if not isinstance(cond, sympy.core.relational.Relational):
            continue
        neg = _NEGATED_REL.get(type(cond))
        if neg is None:
            continue
        flipped = neg(cond.lhs, cond.rhs)
        gap = flipped.lhs - flipped.rhs
        if isinstance(flipped, sympy.Ge):
            gaps.append((gap, False))
            preds.append(sympy.Q.nonnegative(gap))
        elif isinstance(flipped, sympy.Gt):
            gaps.append((gap, True))
            preds.append(sympy.Q.positive(gap))
        elif isinstance(flipped, sympy.Le):
            gaps.append((-gap, False))
            preds.append(sympy.Q.nonnegative(-gap))
        elif isinstance(flipped, sympy.Lt):
            gaps.append((-gap, True))
            preds.append(sympy.Q.positive(-gap))
        elif isinstance(flipped, sympy.Ne):
            nonzero.append(gap)
            preds.append(sympy.Q.nonzero(gap))
    return gaps, nonzero, preds


def _returns_no_value(out) -> bool:
    """Whether a call's result is a nan or an infinity (a scalar, or an
    array with any non-finite element), or a complex number off the
    real line, which has no value over the reals."""
    import math
    if isinstance(out, complex) and out.imag != 0:
        return True
    try:
        return not math.isfinite(complex(out).real) \
            or not math.isfinite(complex(out).imag)
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        import numpy as np
        arr = np.asarray(out, dtype=float)
        return bool(arr.size) and not bool(np.isfinite(arr).all())
    except Exception:
        return False


def _certified_guard(cond, witness: dict, ext_params: dict,
                     domain: dict) -> "str | None":
    """Intent:
        A certificate, in words, that the raise guard `cond` holds
        somewhere in the declared domain near derive's witness, checked
        by interval balls (`_exact_witness`) and not by the solver that
        found the witness; None when it cannot be certified. One free
        coordinate only: `G < 0` (or `<=`) by a ball strictly below zero
        at a rational point near the witness; `G == 0` (or `<=`) by
        certified opposite signs at the ends of a small rational
        interval inside the domain over which G is continuous (a finite
        enclosure of G over the whole interval, built from continuous
        operations only), so G has a root inside it.
    """
    from .._exact_witness import (Undecided, ball, certified_sign, in_bound,
                                  rational_near)
    from .._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    if not isinstance(cond, (sympy.Eq, sympy.Lt, sympy.Le, sympy.Gt,
                             sympy.Ge)):
        return None
    g = cond.lhs - cond.rhs
    if isinstance(cond, (sympy.Gt, sympy.Ge)):
        g = -g
    free = list(g.free_symbols)
    if len(free) != 1:
        return None
    sym = free[0]
    name = next((n for n, s in ext_params.items() if s == sym), None)
    if name is None or sym not in witness:
        return None
    bound = (domain or {}).get(name)

    def inside(q) -> bool:
        return bound is None or in_bound(q, bound)

    def check():
        r = rational_near(witness[sym])
        if isinstance(cond, (sympy.Lt, sympy.Le, sympy.Gt, sympy.Ge)):
            if inside(r) and certified_sign(g, {sym: r}) < 0:
                return (f"certified by interval arithmetic: "
                        f"{sympy.sstr(g)} < 0 at {name} = {r}")
            if isinstance(cond, (sympy.Lt, sympy.Gt)):
                return None
        for digits in (30, 15):
            width = Fraction(1, 10 ** digits)
            a, b = r - width, r + width
            if not (inside(a) and inside(b) and inside(r)):
                continue
            sa, sb = certified_sign(g, {sym: a}), certified_sign(g, {sym: b})
            if sa * sb < 0:
                ball(g, {sym: (a, b)}, 200)
                return (f"certified by interval arithmetic: "
                        f"{sympy.sstr(g)} changes sign over {name} in "
                        f"{sympy.Float(sympy.Rational(r.numerator, r.denominator), digits + 5)}"
                        f" ± 1e-{digits} and is continuous there, so it is "
                        f"zero inside")
        return None
    try:
        return _with_timeout(check, FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    except (Undecided, ArithmeticError, TypeError, ValueError):
        return None


def _call_at_witness(callable_target, arg_exprs: list,
                     witness: dict) -> "tuple | None":
    """Intent:
        The real call executed at the candidate witness point:
        `("raised", exception)` or `("returned", value)`, or None when
        an argument has no real numeric value there. Each substituted
        argument expression is evaluated numerically.
    """
    try:
        annotations = [prm.annotation for prm in
                       callable_signature(callable_target).parameters.values()]
    except (TypeError, ValueError):
        annotations = []
    vals = []
    for i, expr in enumerate(arg_exprs):
        try:
            e = sympy.sympify(expr).subs(witness)
            # an argument symbol the guard never constrained has no
            # witness coordinate: any concrete value serves, since the
            # claim leaves it free at this point
            e = e.subs({s: sympy.Integer(1) for s in e.free_symbols})
            v = complex(sympy.N(e))
        except TimeoutError:
            raise
        except Exception:
            return None
        if abs(v.imag) > 1e-12:
            return None
        # a float-annotated parameter always gets a float; otherwise an
        # integral value is passed as int, since a float where the code
        # expects an int (a range() bound) would raise a TypeError that
        # has nothing to do with the guard under test
        annotation = annotations[i] if i < len(annotations) else None
        if annotation is float or annotation == "float":
            vals.append(float(v.real))
        else:
            vals.append(int(v.real) if float(v.real).is_integer() else v.real)
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ("returned", _exits.call(callable_target, *vals))
    except TimeoutError:
        raise
    except Exception as e:
        return ("raised", e)


def _witness_corroborated(callable_target, arg_exprs: list,
                          witness: dict, exc: "str | None" = None) -> bool:
    """Intent:
        True only when the real call, executed at the candidate
        witness point, actually raises, the executed-witness bar a
        guard disproof must clear; for a `NO_VALUE` guard, a call that
        returns a nan, an infinity or a complex value corroborates too.
        Any evaluation failure, or a call that returns a (finite) value,
        refuses corroboration.
    """
    from ._partiality import NO_VALUE
    outcome = _call_at_witness(callable_target, arg_exprs, witness)
    if outcome is None:
        return False
    if outcome[0] == "raised":
        return True
    return exc == NO_VALUE and _returns_no_value(outcome[1])


def _side_is_none(*sides) -> bool:
    """Whether a side of the claim's relation is the literal None
    (`f(x) == None`)."""
    for side in sides:
        if not side:
            continue
        try:
            tree = ast.parse(str(side).strip(), mode="eval")
        except SyntaxError:
            continue
        if isinstance(tree.body, ast.Constant) and tree.body.value is None:
            return True
    return False


def _walk_with_none_exits(fn, facts, domain: "dict | None" = None,
                          missed_out: "list | None" = None) -> tuple:
    """Intent:
        `partiality_walk` over `fn`, with every way its body hands back
        a None its return type does not declare added as an `ABSENT`
        guard. Such a None is no value, so a proof of a value claim
        over a region that reaches it does not stand. A return type
        that declares None (`Optional[float]`, `Any`) makes the None a
        value, and no guard is added.
    """
    from .._missing_words import declared_optional_return
    from ._partiality import ABSENT, partiality_walk
    if declared_optional_return(fn) is not None:
        return partiality_walk(fn, facts, domain, missed_out=missed_out)
    regions: list = []
    guards, unread = partiality_walk(fn, facts, domain, missed_out=missed_out,
                                     none_out=regions)
    return list(guards) + [(r, ABSENT) for r in regions], unread


def _returned_words(callable_target, arg_exprs: list, witness: dict) -> str:
    """What the real call did at the witness, for a counterexample: the
    complex value, nan or infinity it returned, or the exception it
    raised; empty when it returned an ordinary value."""
    outcome = _call_at_witness(callable_target, arg_exprs, witness)
    if outcome is None:
        return ""
    kind, value = outcome
    if kind == "raised":
        return f"raised {_exits.exception_name(value)}"
    if isinstance(value, complex) or getattr(value, "dtype", None) is not None \
            and getattr(value.dtype, "kind", "") == "c":
        return f"returned the complex value {value!r}"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return ""
    if f != f:
        return "returned nan"
    if f in (float("inf"), float("-inf")):
        return f"returned {f!r}"
    return ""


def _guard_part_excluded(part, domain: dict, ext_params: dict,
                         assumptions: "_AssumptionContext") -> bool:
    """Intent:
        Whether the relational raise-guard `part` holds nowhere in the
        domain: by the relational-truth hull, roots outside the domain,
        the assumption context, then the one-signedness certificates. A
        conjunction of guards is empty as soon as one conjunct is.
    """
    from ._proof_support import (_nonneg_certificate,
                                 _relational_truth_over_domain)
    truth = _relational_truth_over_domain(part, domain, ext_params)
    if truth is False:
        return True
    if isinstance(part, sympy.Eq) and _roots_outside_domain(part, domain):
        # every point where the guard holds is excluded from the
        # domain (`z == 0` over `C \ {0}`)
        return True
    if assumptions.excludes_guard(part, domain, ext_params):
        return True
    if isinstance(part, sympy.Lt):
        try:
            certified = _nonneg_certificate(
                sympy.expand(part.lhs - part.rhs), domain, ext_params)
        except TimeoutError:
            raise
        except Exception:
            certified = None
        if certified is not None:
            return True
    if isinstance(part, (sympy.Eq, sympy.Le)):
        # an equality (or `G <= 0`) guard is provably empty when G
        # is STRICTLY one-signed; the strict certificate sees a
        # denominator like (k - m*w^2)^2 + (c*w)^2 with c bounded
        # away from zero, which the hull straddles
        from ._proof_support import _positive_certificate
        big_g = sympy.expand(part.lhs - part.rhs)
        try:
            certified = (_positive_certificate(big_g, domain, ext_params)
                         or (_positive_certificate(-big_g, domain,
                                                   ext_params)
                             if isinstance(part, sympy.Eq) else None))
        except TimeoutError:
            raise
        except Exception:
            certified = None
        if certified is not None:
            return True
    return False


def _raise_region_verdict(lhs_src: str, rhs_src: str, lifted,
                          guards: list, domain: dict,
                          bound_funcs: dict | None = None,
                          assumed_gaps: list | None = None,
                          assumed_nonzero: list | None = None,
                          aux_guards: dict | None = None,
                          callables: dict | None = None) -> "ProofResult | None":
    """Intent:
        The pedantic reading of a value claim against functions that
        can raise: at any point of the declared domain where one of
        the claim's calls (to f OR to a bound function) hits a raise
        guard, that call has no value and the claim is FALSE there.
        Exhibit such a point (disproven, with the remedy named), or
        prove every call avoids every guard (None: the value
        expressions stand); anything in between is undecided, never
        assumed away.

    Notes:
        Orchestration only, the walk, the extended symbol map, the
        witness candidates, and the assumption rules each live in
        their own helper above. Exclusion, in order per guard: the
        relational-truth hull over the domain, the assumption context,
        then (for `G < 0` guards) the nonnegativity certificate. The
        caller wall-clocks this whole function; every internal broad
        except re-raises TimeoutError so the alarm is never swallowed.
    """
    sub_conds = _call_guard_conditions(lhs_src, rhs_src, lifted, guards,
                                       bound_funcs, aux_guards)
    if sub_conds is None:
        # the analysis itself declined (an unliftable argument, an
        # unparseable law): the guards stand UNEXCLUDED, never read
        # a failed analysis as "no guards"
        return ProofResult(
            "undecided",
            sketch="a call's arguments could not be analyzed against the "
                   "raise guards, narrow the domain to where every call "
                   "returns, or state the raising region as its own "
                   "raises(...) claim")
    if not sub_conds:
        return None
    ext_params = _extended_params(lifted.params, sub_conds)
    candidates = _witness_candidates(ext_params, domain)
    if candidates is None:
        return None
    points, base = candidates
    assumptions = _AssumptionContext(gaps=list(assumed_gaps or []),
                                     nonzero=list(assumed_nonzero or []))

    undecided = False
    uncorroborated = False
    for cond, exc, call_text, target_name, arg_exprs, fixed in sub_conds:
        # note: three exclusion tiers, cheapest first, domain hull,
        # assumed region, then the PSD certificate for sqrt-style
        # `G < 0` guards the hull straddles
        parts = ((cond, *cond.args) if isinstance(cond, sympy.And)
                 else (cond,))
        if any(_guard_part_excluded(part, domain, ext_params, assumptions)
               for part in parts):
            continue
        witness = _find_guard_witness(cond, points, base, ext_params,
                                      domain, assumptions)
        from ._partiality import ABSENT
        if exc == ABSENT and _side_is_none(lhs_src, rhs_src):
            # a claim that states None as a side declares the absence,
            # as an Optional[...] return type does
            continue
        if exc == ABSENT:
            # f hands back a None its return type does not declare
            # somewhere in the domain: no value there, so the value
            # expressions prove nothing, and the calls decide the claim
            # with the None as a value of its own
            at = ("" if witness is None else " (at " + ", ".join(
                f"{name} = {_witness_value_text(witness[sym])}"
                for name, sym in ext_params.items() if sym in witness) + ")")
            return ProofResult(
                "undecided",
                sketch=f"{call_text} can return None inside the declared "  # :draft
                       f"domain{at}, which its return type does not "
                       f"declare, so the calls decide the claim",
                meta={"mathema.engine": "undeclared-none"})
        if witness is not None:
            # a disproof requires an EXECUTED witness: the real call,
            # run at this point, must actually raise. A symbolic
            # witness the execution refutes is an engine artifact
            # (the false-falsified family), never a counterexample.
            target = (callables or {}).get(target_name)
            certified = None
            if target is None or not _witness_corroborated(
                    target, arg_exprs, witness, exc):
                # every float call returns there; the guard is checked at
                # the exact witness by certified interval balls instead
                certified = _certified_guard(cond, witness, ext_params,
                                             domain)
                if certified is None:
                    uncorroborated = True
                    undecided = True
                    continue
            # a coordinate the claim's evaluation point fixes is named
            # at that value, the one the executed call used
            at_witness = {**witness, **fixed}
            where = ", ".join(f"{name} = {_witness_value_text(at_witness[sym])}"
                              for name, sym in ext_params.items()
                              if sym in at_witness)
            from ._partiality import NO_VALUE
            fails = ("has no value" if exc == NO_VALUE
                     else f"raises {exc or 'an exception'}")
            # the counterexample states what the executed call did when
            # the sketch cannot: the value it returned where it has no
            # value, and the exit code of an exit
            shown = (_returned_words(target, arg_exprs, witness)
                     if exc in (NO_VALUE, "SystemExit")
                     and target is not None else "")
            return ProofResult(
                "disproven",
                sketch=f"{call_text} {fails} inside the declared "
                       f"domain (guard {_cond_text(cond)} holds at {where}"
                       + (f"; {certified}" if certified else "")
                       + "), so the claim has no value there, narrow the "
                       "claim's domain to where every call returns, or "
                       "state the raising region as its own raises(...) "
                       "claim",
                counterexample=(f"{where}: {call_text} {shown}" if shown
                                else where),
                witness=_witness_numbers(
                    {name: at_witness[sym] for name, sym in ext_params.items()
                     if sym in at_witness}),
                meta=({"mathema.witness_certified": certified,
                       "mathema.witness_point": {
                           name: _witness_exact_text(at_witness[sym])
                           for name, sym in ext_params.items()
                           if sym in at_witness},
                       "mathema.witness_raises": exc or NO_VALUE}
                      if certified else {"mathema.witness_executed": True}))
        undecided = True
    if undecided:
        meta = ({"mathema.engine": "guard-witness-uncorroborated"}
                if uncorroborated else {})
        return ProofResult(
            "undecided",
            sketch="a call's arguments may reach a raise guard inside the "
                   "declared domain and neither a witness nor an exclusion "
                   "could be established, narrow the domain to where every "
                   "call returns, or state the raising region as its own "
                   "raises(...) claim", meta=meta)
    return None


def _nonpositive_integer_region(u):
    """Where `u` is 0, -1, -2, ...: the poles of the gamma function."""
    return sympy.And(sympy.Le(u, 0), sympy.Eq(u, sympy.floor(u)))


#: the claim grammar's functions with no real value somewhere: name ->
#: builder of the region over the lifted argument(s), and whether the
#: region is a statement over real arguments only
_CLAIM_FUNCTION_REGIONS: dict = {
    "sqrt": (lambda u: sympy.Lt(u, 0), True),
    "log": (lambda u, *b: sympy.Or(sympy.Le(u, 0),
                                   *[sympy.Le(v, 0) for v in b],
                                   *[sympy.Eq(v, 1) for v in b]), True),
    "ln": (lambda u: sympy.Le(u, 0), True),
    "log2": (lambda u: sympy.Le(u, 0), True),
    "log10": (lambda u: sympy.Le(u, 0), True),
    "asin": (lambda u: sympy.Gt(sympy.Abs(u), 1), True),
    "acos": (lambda u: sympy.Gt(sympy.Abs(u), 1), True),
    "atanh": (lambda u: sympy.Ge(sympy.Abs(u), 1), True),
    "acosh": (lambda u: sympy.Lt(u, 1), True),
    "tan": (lambda u: sympy.Eq(sympy.cos(u), 0), False),
    "sec": (lambda u: sympy.Eq(sympy.cos(u), 0), False),
    "cot": (lambda u: sympy.Eq(sympy.sin(u), 0), False),
    "csc": (lambda u: sympy.Eq(sympy.sin(u), 0), False),
    "gamma": (_nonpositive_integer_region, False),
    "lgamma": (_nonpositive_integer_region, False),
    "loggamma": (_nonpositive_integer_region, False),
    "factorial": (lambda u: _nonpositive_integer_region(u + 1), False),
}


#: the lifted functions with no real value somewhere, by sympy class
#: name: the region of their argument where they have none
_REAL_ONLY_REGIONS: dict = {
    "log": lambda u: sympy.Le(u, 0),
    "asin": lambda u: sympy.Gt(sympy.Abs(u), 1),
    "acos": lambda u: sympy.Gt(sympy.Abs(u), 1),
    "acosh": lambda u: sympy.Lt(u, 1),
    "atanh": lambda u: sympy.Ge(sympy.Abs(u), 1),
}


def _real_only_guards(expr, domain: dict) -> list:
    """Intent:
        The no-value guards `[(region, NO_VALUE)]` of a lifted body over
        the reals, read from the lifted expression itself: a power with
        a non-integer exponent has none where its base is negative, and
        a logarithm, arcsine, arccosine, inverse hyperbolic cosine or
        tangent none outside their real domains. The lift reads every
        such call as the function over the reals whether or not a
        compendium row states its definedness, so the mathematics never
        takes a complex value for one. Empty when a parameter ranges
        over C.
    """
    from ..probing import _bound_is_complex
    from ._partiality import NO_VALUE
    if any(_bound_is_complex(b) for b in domain.values()):
        return []
    exprs = expr if isinstance(expr, tuple) else (expr,)
    out: list = []

    def add(region) -> None:
        if region not in (sympy.true, sympy.false) \
                and region not in [r for r, _ in out]:
            out.append((region, NO_VALUE))

    def walk(node, context) -> None:
        # `context` is the branch condition under which `node` is
        # evaluated: a Piecewise evaluates a piece only where its own
        # condition holds and no earlier one does
        if isinstance(node, sympy.Piecewise):
            earlier = sympy.false
            for piece, cond in node.args:
                here = sympy.And(context, cond, sympy.Not(earlier))
                if here is not sympy.false:
                    walk(piece, here)
                    if not isinstance(cond, sympy.logic.boolalg.BooleanAtom):
                        walk(cond, sympy.And(context, sympy.Not(earlier)))
                earlier = sympy.Or(earlier, cond)
            return
        region = None
        if isinstance(node, sympy.Pow):
            k = node.exp
            if k.is_number and k.is_real and k.is_integer is False \
                    and node.base.free_symbols:
                region = sympy.Lt(node.base, 0)
        elif isinstance(node, sympy.Function):
            build = _REAL_ONLY_REGIONS.get(type(node).__name__.lower())
            if build is not None and len(node.args) == 1 \
                    and node.args[0].free_symbols:
                region = build(node.args[0])
        if region is not None:
            add(region if context is sympy.true
                else sympy.And(context, region))
        for arg in node.args:
            if isinstance(arg, sympy.Basic):
                walk(arg, context)

    for e in exprs:
        if isinstance(e, sympy.Basic):
            walk(e, sympy.true)
    return out


def _integer_valued_over(expr, integer_names: set) -> bool:
    """Whether `expr` is an integer at every point, reading the names
    whose domain admits only integers as integers."""
    swap = {s: sympy.Dummy(str(s), integer=True) for s in expr.free_symbols
            if str(s) in integer_names}
    if len(swap) != len(expr.free_symbols):
        return False
    return bool(expr.subs(swap).is_integer)


def _claim_side_regions(src: str, build, complex_names: set,
                        integer_names: "set | None" = None) -> list:
    """Intent:
        The regions where the claim's own expression `src` has no real
        value, read from its syntax before sympy evaluates anything (a
        built `x/x` is already 1): `[(region, text)]`, one per division,
        power and partial grammar function, each operand lifted on its
        own. An operand that does not lift contributes nothing.

    Notes:
        A division contributes its divisor's zero set; a power a zero
        base with a negative exponent, and a negative base with an
        exponent not known to be an integer; a function its row of
        `_CLAIM_FUNCTION_REGIONS`. A region stated over real arguments
        is left out when the operand reads a name bound to C. A name in
        `integer_names` reads as an integer. An operand under a limit,
        integral, sum or product that reads its bound variable
        contributes nothing.
    """
    integer_names = integer_names or set()
    try:
        tree = ast.parse(src or "0", mode="eval")
    except SyntaxError:
        return []

    def lifted(node):
        try:
            value = build(ast.unparse(node))
        except TimeoutError:
            raise
        except Exception:
            return None
        if isinstance(value, tuple) or not isinstance(value, sympy.Basic):
            return None
        return value

    def complex_operand(node) -> bool:
        return any(isinstance(n, ast.Name) and n.id in complex_names
                   for n in ast.walk(node))

    # an operand reading a variable a limit, integral, sum or product
    # binds is never evaluated over the claim's domain
    bound_reads: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("lim", "integrate", "Sum", "Prod",
                                     "cauchy_pv") \
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Name):
            bound = node.args[1].id
            for sub in ast.walk(node):
                if any(isinstance(n, ast.Name) and n.id == bound
                       for n in ast.walk(sub)):
                    bound_reads.add(id(sub))

    out: list = []
    for node in ast.walk(tree):
        if id(node) in bound_reads:
            continue
        if isinstance(node, ast.BinOp) \
                and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            divisor = lifted(node.right)
            if divisor is not None and divisor.free_symbols:
                out.append((sympy.Eq(divisor, 0), ast.unparse(node)))
            elif divisor is not None and divisor.is_zero:
                out.append((sympy.true, ast.unparse(node)))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, exponent = lifted(node.left), lifted(node.right)
            if base is None or exponent is None:
                continue
            if exponent.is_number and exponent.is_real \
                    and exponent >= 0 and float(exponent).is_integer():
                continue
            out.append((sympy.And(sympy.Eq(base, 0), sympy.Lt(exponent, 0)),
                        ast.unparse(node)))
            integral = exponent.is_integer or (
                exponent.is_number and exponent.is_real
                and float(exponent).is_integer()) or (
                bool(exponent.free_symbols)
                and _integer_valued_over(exponent, integer_names))
            if not integral and not complex_operand(node.left):
                out.append((sympy.Lt(base, 0), ast.unparse(node)))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _CLAIM_FUNCTION_REGIONS \
                and not node.keywords:
            builder, real_only = _CLAIM_FUNCTION_REGIONS[node.func.id]
            if real_only and complex_operand(node):
                continue
            args = [lifted(a) for a in node.args]
            if not args or any(a is None for a in args):
                continue
            try:
                region = builder(*args)
            except TypeError:
                continue
            out.append((region, ast.unparse(node)))
    return [(region, text) for region, text in out
            if region is not sympy.false]


def _claim_side_verdict(lhs_src: str, rhs_src: str, build, domain: dict,
                        params: dict, assumed_gaps: list,
                        assumed_nonzero: list,
                        int_params: "set | None" = None) -> "ProofResult | None":
    """Intent:
        Whether the claim's own sides have a real value at every point
        of the domain: None when each region where one has none is
        provably empty there (or outside the premises), a disproof
        naming a point inside an explicitly bound domain where one
        holds (the corroboration gate executes it), else undecided.
        `int_params` names the parameters called with an int.
    """
    from ._proof_support import (_nonneg_certificate, _positive_certificate,
                                 _relational_truth_over_domain)
    from ..probing import _bound_is_complex
    from ..domain import bound_assumptions
    complex_names = {n for n, b in domain.items() if _bound_is_complex(b)}
    integer_names = set()
    for n, b in domain.items():
        try:
            if (bound_assumptions(b) or {}).get("integer"):
                integer_names.add(n)
        except Exception:
            continue
    integer_names |= {str(s) for s in params.values()
                      if getattr(s, "is_integer", False)}
    integer_names |= set(int_params or ())
    regions = (_claim_side_regions(lhs_src, build, complex_names,
                                   integer_names)
               + _claim_side_regions(rhs_src, build, complex_names,
                                     integer_names))
    if not regions:
        return None
    names = {str(sym): sym for sym in params.values()}
    assumptions = _AssumptionContext(gaps=list(assumed_gaps),
                                     nonzero=list(assumed_nonzero))
    for region, text in regions:
        ext = {**names, **{str(s): s for s in region.free_symbols
                           if str(s) not in names}}
        if _relational_truth_over_domain(region, domain, ext) is False:
            continue
        if assumptions.excludes_guard(region, domain, ext):
            continue
        gap = (sympy.expand(region.lhs - region.rhs)
               if isinstance(region, (sympy.Lt, sympy.Le, sympy.Eq))
               else sympy.nan)
        try:
            if isinstance(region, sympy.Lt) \
                    and _nonneg_certificate(gap, domain, ext) is not None:
                continue
            if isinstance(region, (sympy.Eq, sympy.Le)) and (
                    _positive_certificate(gap, domain, ext) is not None
                    or (isinstance(region, sympy.Eq)
                        and _positive_certificate(-gap, domain, ext)
                        is not None)):
                continue
        except TimeoutError:
            raise
        except Exception:
            pass
        candidates = _witness_candidates(ext, domain)
        witness = None
        if candidates is not None:
            points, base = candidates
            witness = _find_guard_witness(region, points, base, ext, domain,
                                          assumptions)
        explicit = all(str(s) in domain for s in region.free_symbols)
        if witness is not None and explicit:
            where = ", ".join(f"{name} = {_witness_value_text(witness[sym])}"
                              for name, sym in ext.items() if sym in witness)
            return ProofResult(
                "disproven",
                sketch=f"the claim's own side has no real value at {where}: "
                       f"{text} has none where {_cond_text(region)}, which "
                       f"the declared domain does not exclude; narrow the "
                       f"claim's domain to where every side of it is real",
                counterexample=where,
                witness=_witness_numbers(
                    {name: witness[sym] for name, sym in ext.items()
                     if sym in witness}))
        return ProofResult(
            "undecided",
            sketch=f"the claim's own side may have no real value inside the "
                   f"declared domain: {text} has none where "
                   f"{_cond_text(region)}, which neither a witness nor an "
                   f"exclusion settles")
    return None


def _witness_numbers(point: dict) -> "dict | None":
    """A witness point with each coordinate as a Python number: a sympy
    integer as an int, any other real value as a float. None when some
    coordinate has no real numeric value."""
    out = {}
    for name, value in point.items():
        try:
            if getattr(value, "is_Integer", False) or isinstance(value, int):
                out[name] = int(value)
            else:
                out[name] = float(value)
        except (TypeError, ValueError):
            return None
    return out


def _witness_exact_text(value) -> str:
    """A witness coordinate as the exact number it is, as text: a sympy
    float as its binary fraction (`3/10`-style `p/q`), anything else as
    sympy prints it."""
    if isinstance(value, sympy.Float):
        exact = sympy.Rational(value)
        return f"{exact.p}/{exact.q}"
    return str(value)


def _witness_value_text(value) -> str:
    """A witness coordinate as a reader would type it: a sympy float in
    Python's own spelling (`2.68e+154`), anything else as sympy prints it."""
    if isinstance(value, sympy.Float):
        return repr(float(value))
    return str(value)


def _clear_of_edge(edge, direction: int):
    """A point a whole magnitude past `edge` in `direction` (+1 above,
    -1 below): an integer while that is short to state, a float beyond
    1e15, where an exact integer would run to hundreds of digits."""
    step = sympy.Max(1, abs(edge))
    point = edge + direction * step
    if abs(point) > 10**15:
        return sympy.Float(float(point), 3)
    return sympy.ceiling(point) if direction > 0 else sympy.floor(point)


def _solved_witness(cond, sym, bound):
    """Intent:
        An exact point satisfying a one-symbol relational guard inside
        the declared bound (the whole line when unbounded), via
        solveset, or None when the region is empty or has no
        pickable point.
    """
    from ..domain import bound_to_sympy_set
    try:
        region = sympy.solveset(cond, sym, sympy.S.Reals)
        dom_set = bound_to_sympy_set(bound) if bound is not None else sympy.S.Reals
        hit = sympy.Intersection(region, dom_set)
    except TimeoutError:
        raise
    except Exception:
        return None
    pieces = hit.args if isinstance(hit, sympy.Union) else (hit,)
    for piece in pieces:
        if isinstance(piece, sympy.Interval):
            lo, hi = piece.start, piece.end
            if lo.is_finite and hi.is_finite:
                return (lo + hi) / 2
            # past a single finite edge, step a whole magnitude beyond it
            # and round to an integer, so the point stays clear of the
            # edge once converted to a float
            if lo.is_finite:
                return _clear_of_edge(lo, 1)
            if hi.is_finite:
                return _clear_of_edge(hi, -1)
            return sympy.Integer(0)
        if isinstance(piece, sympy.FiniteSet) and piece.args:
            return piece.args[0]
    return None


def _cond_text(cond) -> str:
    try:
        return str(cond)
    except TimeoutError:
        raise
    except Exception:
        return "<condition>"


def _guard_relevant_params(facts, params: dict) -> "set | None":
    """Intent:
        The signature parameters whose values the function's branch
        guards actually depend on, directly by name, or through an
        affine local traceable to them. `None` when a guard involves
        something untraceable (then every parameter must be treated as
        relevant).
    """
    if facts.tree is None:
        return None
    relevant: set = set()
    locals_map = _affine_locals(facts.tree,
                                _unmodified_params(facts.tree, set(facts.params)),
                                params)
    symbol_names = {str(sym): name for name, sym in params.items()}
    for node in ast.walk(facts.tree):
        if not isinstance(node, ast.If):
            continue
        for name_node in ast.walk(node.test):
            if not isinstance(name_node, ast.Name):
                continue
            name = name_node.id
            if name in facts.params:
                relevant.add(name)
            elif name in locals_map:
                for sym in locals_map[name].free_symbols:
                    mapped = symbol_names.get(str(sym))
                    if mapped is None:
                        return None
                    relevant.add(mapped)
            else:
                return None   # an untraceable guard input
    return relevant


def _pruned_lift_valid_for_calls(fn, facts, lhs_src: str, rhs_src: str,
                                 domain: dict, conditioned,
                                 max_callee_depth: int,
                                 relevant: "set | None") -> bool:
    """Intent:
        Is the domain-pruned (single-branch) lift valid for every
        `f(...)` call in the claim? A call's argument may range
        elsewhere than the bare parameter (`f(1-p)`, `f(2*x)`), and
        the pruned body is only sound there if the pruning decides the
        SAME way over the argument's own range, so for each
        transformed call this re-runs the pruning over the argument
        hulls and requires the identical resolved body.

    Notes:
        Guard-irrelevant parameters (`f(dh + c, t, ds)` when only `t`
        is guarded) never constrain anything. A hull that can't be
        computed, or a re-pruning that resolves differently (`f(-x)`
        on an x-guarded abs), answers False; the caller must then
        use a lift that is valid everywhere.
    """
    from ._proof_support import _interval_bounds
    from ..domain import Interval

    ext_params = dict(conditioned.params)
    for name in domain:
        if name not in ext_params:
            ext_params[name] = sympy.Symbol(name, real=True)
    temp_lifted = Lifted(expr=conditioned.expr, params=dict(conditioned.params),
                         sig_params=list(conditioned.sig_params),
                         aggregate=dict(conditioned.aggregate),
                         opaque=conditioned.opaque)
    aux: dict = {name: sym for name, sym in ext_params.items()
                 if name not in conditioned.params}
    seen: set = set()
    for src in (lhs_src, rhs_src):
        if not src:
            continue
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            per_call = dict(domain)
            transformed = False
            for p, arg in zip(conditioned.sig_params, node.args):
                if relevant is not None and p not in relevant:
                    continue
                if isinstance(arg, ast.Name) and arg.id == p:
                    continue
                ok, lit = _literal_value(arg)
                if (ok and isinstance(lit, (int, float))
                        and not isinstance(lit, bool)):
                    per_call[p] = (float(lit), float(lit))
                    transformed = True
                    continue
                try:
                    # the claim walker, not the body lifter: an argument
                    # may itself contain f(...) (nested application) or a
                    # claim-level free variable, both of which resolve
                    # here exactly as they would in the law itself. Every
                    # nested call is separately validated by this same
                    # loop, since ast.walk visits it as its own node.
                    arg_expr = _law_to_sympy(arg, temp_lifted,
                                             set(conditioned.params), aux)
                except (NotSymbolic, Exception):
                    return False
                if isinstance(arg_expr, tuple) or isinstance(arg_expr, _SymbolicArray):
                    return False
                hull = _interval_bounds(arg_expr, domain, ext_params)
                if hull is None:
                    return False
                lo = hull.min if isinstance(hull, sympy.AccumBounds) else hull
                hi = hull.max if isinstance(hull, sympy.AccumBounds) else hull
                per_call[p] = Interval(lo, hi)
                transformed = True
            if not transformed:
                continue
            key = tuple(sorted((p, repr(b)) for p, b in per_call.items()))
            if key in seen:
                continue
            try:
                repruned = lift_conditioned(fn, facts, per_call,
                                            max_callee_depth=max_callee_depth)
            except TimeoutError:
                raise
            except Exception:
                return False
            if (repruned is None or repruned.kind != conditioned.kind
                    or repruned.expr != conditioned.expr):
                return False
            seen.add(key)
    return True


def _guard_cut_points(facts) -> dict:
    """Intent:
        The literal values a function's own branch guards compare an
        unmodified parameter against, per parameter, the natural
        places to split a declared domain so every guard decides on
        each piece.

    Notes:
        Only bare-name-vs-literal comparisons contribute (either side
        of any op in a chained comparison); a guard over a derived
        expression or between two parameters has no single cut value on
        one parameter's axis. Returns `{param_name: {cut, ...}}`,
        empty when the body has no such guard.
    """
    if facts.tree is None:
        return {}
    unmodified = _unmodified_params(facts.tree, set(facts.params))
    cuts: dict = {}
    for node in ast.walk(facts.tree):
        if not isinstance(node, ast.If):
            continue
        for cmp_node in ast.walk(node.test):
            if not isinstance(cmp_node, ast.Compare):
                continue
            operands = [cmp_node.left, *cmp_node.comparators]
            for left, right in zip(operands, operands[1:]):
                for name_node, lit_node in ((left, right), (right, left)):
                    if not isinstance(name_node, ast.Name):
                        continue
                    if name_node.id not in unmodified:
                        continue
                    ok, lit = _literal_value(lit_node)
                    if ok and isinstance(lit, (int, float)) and not isinstance(lit, bool):
                        cuts.setdefault(name_node.id, set()).add(float(lit))
    return cuts



def _guard_condition_params(facts) -> set:
    """Intent:
        The unmodified signature parameters a branch guard mentions at
        all, comparison or not; a bare `if flag:`, an `is True`, a
        `not flag and x > 0` all count. _guard_cut_points only sees
        name-vs-literal comparisons, so it can never nominate the
        parameter of a truthiness or identity guard for a domain
        split; this is the wider net for the finite-set split, where
        no cut value is needed.
    """
    if facts.tree is None:
        return set()
    unmodified = _unmodified_params(facts.tree, set(facts.params))
    named: set = set()
    for node in ast.walk(facts.tree):
        # an `if` statement or a ternary: both branch on their test
        if not isinstance(node, (ast.If, ast.IfExp)):
            continue
        for sub in ast.walk(node.test):
            if isinstance(sub, ast.Name) and sub.id in unmodified:
                named.add(sub.id)
    return named

def _opaque_pins(lifted, domain: dict) -> dict:
    """The symbol of each parameter whose domain is one non-numeric
    value (`side in {"buy"}`, the piece a finite-set split hands a
    sub-proof) mapped to the opaque symbol the lift registered for that
    value, so a branch on `side == "buy"` is decided by substitution."""
    from ..domain import Domain, _is_enumerated, is_sentinel
    opaque = getattr(lifted, "opaque", None)
    if opaque is None:
        return {}
    pins: dict = {}
    for p, sym in lifted.params.items():
        bound = domain.get(p)
        if isinstance(bound, Domain) and _is_enumerated(bound) and not bound.dims:
            values = [v for piece in bound.pieces for v in piece if not is_sentinel(v)]
        elif isinstance(bound, frozenset):
            values = [v for v in bound if not is_sentinel(v)]
        else:
            continue
        if len(values) == 1 and is_opaque_eligible(values[0]) \
                and not isinstance(values[0], bool):
            pins[sym] = opaque.register(values[0])
    return pins


def _decide_opaque_relations(expr, opaque):
    """`expr` with every equality or inequality between two opaque
    symbols decided: the registry is a bijection on values, so two
    distinct symbols stand for two distinct values and are unequal, and
    a symbol equals itself. A `Piecewise` whose condition is decided
    collapses to the piece it selects."""
    if opaque is None:
        return expr
    if isinstance(expr, tuple):
        return tuple(_decide_opaque_relations(e, opaque) for e in expr)
    if isinstance(expr, _SymbolicArray):
        return _SymbolicArray(_decide_opaque_relations(expr.expr, opaque), expr.index,
                              expr.length)
    if not hasattr(expr, "replace"):
        return expr

    def is_opaque(e) -> bool:
        return isinstance(e, sympy.Symbol) and opaque.is_opaque_symbol(e)

    def decide(rel):
        a, b = rel.args
        if is_opaque(a) and is_opaque(b):
            same = a == b
            return sympy.true if (same if isinstance(rel, sympy.Eq) else not same) \
                else sympy.false
        return rel

    try:
        return expr.replace(lambda e: isinstance(e, (sympy.Eq, sympy.Ne)), decide)
    except Exception:
        return expr


def _piece_point(piece):
    """One point of a split piece: its single value when it has one,
    else the midpoint of a finite interval, else a point one unit in
    from its finite end. None for a piece with no such point."""
    if isinstance(piece, frozenset):
        return next(iter(piece)) if len(piece) == 1 else None
    if isinstance(piece, tuple) and len(piece) == 2:
        lo, hi = float(piece[0]), float(piece[1])
        inf = float("inf")
        if lo == hi:
            return lo
        if abs(lo) != inf and abs(hi) != inf:
            return (lo + hi) / 2
        if abs(lo) != inf:
            return lo + 1.0
        if abs(hi) != inf:
            return hi - 1.0
        return 0.0
    return None


def _calculus_vars(src: str) -> set:
    """The names claim text differentiates by, takes a limit in, or
    integrates over (every name for a call whose variable is not a
    plain name)."""
    try:
        tree = ast.parse(src or "0", mode="eval")
    except SyntaxError:
        return set()
    names: set = set()
    everything = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in ("d", "lim", "integrate")):
            continue
        if n.func.id == "d":
            variables = []
            for a in n.args[1:]:
                if isinstance(a, ast.Name) and a.id == _D_AT_SENTINEL:
                    break
                variables.append(a)
        else:
            variables = n.args[1:2]
        for a in variables:
            if isinstance(a, ast.Name):
                names.add(a.id)
            else:
                names |= everything
    return names


def _piece_outside_premise(fn, facts, sub_domain: dict,
                           claim_terms: dict) -> "str | None":
    """Intent:
        Why no point of a piece of a split domain satisfies the claim's
        premise, or None when some point may: a premise bounding one
        parameter by a constant that empties the piece (`assuming x >=
        5` over [-10, 0)), or `assuming is_defined(f)` over a piece
        where one of f's own raise branches holds at every point.
    """
    emptied = premise_empties_domain(sub_domain, set(facts.params),
                                     claim_terms.get("assumption"))
    if emptied is not None:
        return f"no {emptied} there satisfies the premise"
    for lhs_src, rel, rhs_src in claim_terms.get("assumption") or ():
        premise = _premise_relation(lhs_src, rel, rhs_src, facts.params)
        free = list(getattr(premise, "free_symbols", ()))
        if premise is None or len(free) != 1 \
                or sub_domain.get(str(free[0])) is None:
            continue
        if _holds_throughout(sympy.Not(premise), sub_domain):
            return (f"no {free[0]} there satisfies "
                    f"{lhs_src} {rel} {rhs_src}")
    if not claim_terms.get("assume_defined"):
        return None
    try:
        pw = lift_piecewise(fn, facts)
    except TimeoutError:
        raise
    except Exception:
        return None
    for cond, exc in (getattr(pw, "raise_guards", None) or []):
        if _holds_throughout(cond, sub_domain):
            return f"f raises {exc} at every point there"
    return None


def _premise_relation(lhs_src, rel, rhs_src, params):
    """One premise `lhs rel rhs` as a sympy relation over real symbols
    for `params`, or None when it does not read as one."""
    ops = {">=": sympy.Ge, ">": sympy.Gt, "<=": sympy.Le, "<": sympy.Lt,
           "==": sympy.Eq, "!=": sympy.Ne}
    if rel not in ops:
        return None
    names = {p: sympy.Symbol(p, real=True) for p in params}
    try:
        lhs = sympy.sympify(str(lhs_src), locals=names)
        rhs = sympy.sympify(str(rhs_src), locals=names)
        relation = ops[rel](lhs, rhs)
    except Exception:
        return None
    if not isinstance(relation, (sympy.core.relational.Relational,
                                 sympy.logic.boolalg.BooleanAtom)) \
            or not relation.free_symbols <= set(names.values()):
        return None
    return relation


def _named_point(text, params) -> dict:
    """The coordinates a counterexample text names (`x = 21/8, y = 1`)
    for `params`, as floats; those that do not read as a number are
    left out."""
    import re
    out: dict = {}
    for name, value in re.findall(r"\b(\w+)\s*=\s*([^,:;]+)", text or ""):
        if name not in params or name in out:
            continue
        try:
            out[name] = float(sympy.sympify(value.strip()))
        except Exception:
            continue
    return out


def _premise_refuses(fn, facts, point: dict, claim_terms: dict) -> bool:
    """Intent:
        Whether a counterexample point lies outside the claim's premise:
        a premise relation false there, or, under `assuming
        is_defined(f)`, one of f's own raise branches holding there.
        A premise that cannot be evaluated at the point refuses nothing.
    """
    names = {p: sympy.Symbol(p, real=True) for p in facts.params}
    at = {names[p]: sympy.Integer(int(v)) if isinstance(v, bool)
          else sympy.nsimplify(v) for p, v in point.items()
          if p in names and isinstance(v, (int, float))}

    def false_at(relation) -> bool:
        if relation is None or not relation.free_symbols <= set(at):
            return False
        try:
            return relation.subs(at) is sympy.false
        except Exception:
            return False
    for lhs_src, rel, rhs_src in claim_terms.get("assumption") or ():
        if false_at(_premise_relation(lhs_src, rel, rhs_src, facts.params)):
            return True
    if claim_terms.get("assume_defined"):
        try:
            pw = lift_piecewise(fn, facts)
        except TimeoutError:
            raise
        except Exception:
            return False
        for cond, _exc in (getattr(pw, "raise_guards", None) or []):
            cond = cond.subs({s: names[str(s)] for s in cond.free_symbols
                              if str(s) in names})
            if cond.free_symbols <= set(at) and false_at(sympy.Not(cond)):
                return True
    return False


def _holds_throughout(cond, domain: dict) -> bool:
    """Intent:
        Whether a condition over one parameter holds at every point of
        that parameter's declared domain: the domain, as a set of reals,
        lies inside the condition's solution set. False when it cannot
        be shown (several parameters, a bound with no set reading, a
        solve that does not finish).
    """
    from ..domain import bound_to_sympy_set
    from .._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    if cond is sympy.true:
        return True
    free = list(getattr(cond, "free_symbols", ()))
    if len(free) != 1 or domain.get(str(free[0])) is None:
        return False
    try:
        region = bound_to_sympy_set(domain[str(free[0])])
        solved = _with_timeout(
            lambda: sympy.solveset(cond, free[0], sympy.S.Reals),
            FAST_TIMEOUT_SECONDS)
        return bool(region.is_subset(solved))
    except TimeoutError:
        raise
    except Exception:
        return False


def _try_domain_split(fn, facts, lhs_src: str, rhs_src: str, relation: str,
                      domain: dict, tolerance, max_callee_depth: int,
                      extensive: bool, depth: int,
                      **claim_terms) -> ProofResult | None:
    """Intent:
        Marginalize a relation claim over a branch guard the declared
        domain doesn't settle: split one guarded parameter's domain at
        the guard's own comparison literals, prove the claim separately
        on every piece, and combine; proven on every piece is proven
        over the whole domain (the pieces cover it exactly), and a
        disproven piece is a counterexample to the whole claim.

    Notes:
        The multi-line-definition reading of a branched function: each
        piece of the split domain sees a single live definition. One
        parameter is split at a time; a second straddling guard is
        handled by the piece's own recursive attempt, capped at two
        split levels so the number of sub-proofs stays small (each
        level is at most seven pieces). `None` when no guard yields a
        usable split or some piece stays undecided, the caller falls
        back to its ordinary unliftable report. `claim_terms` (the bound
        functions, the premise, `assume_defined`, `exclude_own_guards`)
        reach every piece's proof, so each piece is the claim itself
        over a smaller domain.
    """
    if depth >= 2 or not domain:
        return None
    # a derivative, limit or integral reads the function around a point
    # or across an interval of its variable, which a piece's pruned lift
    # (one branch, fixed by the piece) no longer describes
    calculus_vars = _calculus_vars(lhs_src) | _calculus_vars(rhs_src)
    cuts = _guard_cut_points(facts)
    guard_named = _guard_condition_params(facts)
    for p in facts.params:
        if p in calculus_vars:
            continue
        b = domain.get(p)
        if (isinstance(b, frozenset) and 1 < len(b) <= 8
                and p in guard_named):
            # a finite domain splits exactly into its own values, the
            # natural pieces for a guard the whole set doesn't settle
            # (a bool parameter's {False, True}, a Literal's cases);
            # capped so the sub-proof count stays small
            pieces = [frozenset({v}) for v in sorted(b, key=repr)]
        elif p not in cuts or p not in domain:
            continue
        else:
            pieces = split_bound_at(domain[p], cuts[p])
            if pieces is None:
                continue
        results = []
        left_out = []
        for piece in pieces:
            sub_domain = dict(domain)
            sub_domain[p] = piece
            why = _piece_outside_premise(fn, facts, sub_domain, claim_terms)
            if why is not None:
                left_out.append(f"{render_domain_bound(piece)} ({why})")
                continue
            result = try_prove(fn, facts, lhs_src, rhs_src, relation,
                               domain=sub_domain, tolerance=tolerance,
                               max_callee_depth=max_callee_depth,
                               extensive=extensive, _split_depth=depth + 1,
                               **claim_terms)
            if result.status == "disproven":
                piece_text = render_domain_bound(piece)
                witness = dict(result.witness or {})
                # the sub-proof's witness may not name every parameter:
                # the point its counterexample names, else for the split
                # parameter a point of the piece
                named = _named_point(result.counterexample, facts.params)
                for q, v in named.items():
                    witness.setdefault(q, v)
                if p not in witness:
                    point = _piece_point(piece)
                    if point is not None:
                        witness[p] = point
                if _premise_refuses(fn, facts, witness, claim_terms):
                    # a point outside the claim's premise disproves
                    # nothing
                    return None
                return replace(result, sketch=f"on the sub-domain {p} in "
                               f"{piece_text}: {result.sketch}",
                               witness=witness or result.witness)
            if result.status != "proven":
                return None
            results.append((piece, result))
        if not results:
            return None
        piece_list = ", ".join(render_domain_bound(piece) for piece, _ in results)
        how = ("into its stated values" if isinstance(domain.get(p), frozenset)
               else "at its guard boundaries into")
        outside = (f"; left out, as the claim's premise rules out every "
                   f"point of it: {', '.join(left_out)}" if left_out else "")
        return ProofResult(
            "proven",
            sketch=f"proven piecewise: {p}'s domain split {how} "
                   f"{piece_list}, each piece proven "
                   f"separately{outside}",
            quantifier=_quantifier_clause(set(facts.params),
                                          list(facts.params), domain),
            meta={"mathema.derive_route": "domain_split"})
    return None



def _adopt_piecewise(pw) -> "Lifted":
    """Intent:
        One ConditionedLift piecewise result as a full Lifted: every
        branch rides with its own symbolic guard (branch_complete, so
        domain assumptions never bake into its symbols), and the raise
        regions come along as canonical guards. The single constructor
        behind every adoption site in try_prove.
    """
    from ..grammar import render_canonical
    _display = _display_value(pw.expr)
    return Lifted(expr=pw.expr, params=pw.params,
                  sig_params=pw.sig_params, aggregate=pw.aggregate,
                  unicode=render_canonical(_display)[0],
                  latex=sympy.latex(_display), opaque=pw.opaque,
                  branch_complete=True)

def _tighten_domain_by_assumption(domain: dict, params: dict, assumption) -> dict:
    """Intent:
        `domain`, narrowed by any assumed constraint that bounds a
        single parameter against a constant (`assuming x > 0`).

    Notes:
        A claim is quantified only where its premise holds, so the
        premise is part of the region, and the region has to be as
        tight as everything known about it, or a proof is refused for
        points the claim never covered. `for x in (0,10], f(x) > 0`
        proves on a reciprocal; `assuming x > 0, for x in [-10,10],
        f(x) > 0` states the same region and, without this, only
        reached `holds`, because the interval rung still saw
        [-10, 10].

        Only the shape it can be exact about: one bare parameter
        against a numeric literal. Anything relating two parameters
        (`a <= b`) already reaches the prover as an assumed gap, and
        narrowing a box by it would be wrong; the region is not a
        box. A strict bound tightens to an open endpoint, so `x > 0`
        and `(0, ...]` are the same region rather than nearly the same.

        A premise that empties the region leaves `domain` unchanged;
        `premise_empties_domain` is the question that reports it.
    """
    tightened, emptied = _premise_tightening(domain, params, assumption)
    return domain if emptied is not None else tightened


def premise_empties_domain(domain: dict, params, assumption) -> str | None:
    """Intent:
        The parameter whose declared range no point of which satisfies
        the claim's single-parameter premises (`assuming x > 5` over
        `for x in [0, 1]`), or None when every such range keeps at
        least one point, or no premise bounds a parameter by a
        constant.
    """
    return _premise_tightening(domain, params, assumption)[1]


def _premise_tightening(domain: dict, params, assumption) -> tuple:
    """Intent:
        `(tightened, emptied)`: the domain narrowed by every premise
        that bounds one parameter against a numeric literal, and the
        first parameter whose range that narrowing empties (None when
        none does; `tightened` is then complete).
    """
    if not assumption:
        return domain, None
    from ..domain import Interval
    tightened = dict(domain)
    for lhs_src, rel, rhs_src in assumption:
        name, bound_text, flip = str(lhs_src).strip(), str(rhs_src).strip(), False
        if name not in params:
            name, bound_text, flip = bound_text, name, True
        if name not in params:
            continue
        try:
            value = float(bound_text)
        except (TypeError, ValueError):
            continue
        if rel in ("==", "!="):
            continue
        lower = rel in (">=", ">") if not flip else rel in ("<=", "<")
        strict = rel in (">", "<")
        current = tightened.get(name)
        if isinstance(current, Interval) or (isinstance(current, tuple)
                                             and len(current) == 2
                                             and not isinstance(current, frozenset)):
            lo, hi = current[0], current[1]
            closed_lo = getattr(current, "closed_lo", True)
            closed_hi = getattr(current, "closed_hi", True)
        elif current is None:
            lo, hi, closed_lo, closed_hi = float("-inf"), float("inf"), True, True
        else:
            continue          # a named set, discrete set or Domain: leave it alone
        if lower:
            if value > lo or (value == lo and strict):
                lo, closed_lo = value, not strict
        else:
            if value < hi or (value == hi and strict):
                hi, closed_hi = value, not strict
        if lo > hi or (lo == hi and not (closed_lo and closed_hi)):
            return tightened, name
        tightened[name] = Interval(lo, hi, closed_lo, closed_hi)
    return tightened, None

def _kink_in_domain(loci: list, domain: dict) -> "str | None":
    """The first non-differentiability condition the declared domain
    does not provably exclude, as text, or None when every one is
    excluded."""
    from ._fold import _cond_truth_over
    for locus in loci:
        if locus is sympy.false:
            continue
        if _cond_truth_over(locus, domain or {}) is True:
            continue
        if _roots_outside_domain(locus, domain or {}):
            continue
        return _cond_text(locus)
    return None


def _roots_outside_domain(locus, domain: dict) -> bool:
    """Whether an equality over a single declared parameter has finitely
    many roots, none of them inside that parameter's declared bound:
    its real roots, or over C its complex ones."""
    from .._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from ..domain import domain_contains
    if not isinstance(locus, sympy.Eq) or len(locus.free_symbols) != 1:
        return False
    (sym,) = locus.free_symbols
    bound = domain.get(str(sym))
    if bound is None:
        return False
    from ..probing import _bound_is_complex
    plane = _bound_is_complex(bound)
    try:
        roots = _with_timeout(
            lambda: sympy.solveset(
                locus.lhs - locus.rhs, sym,
                domain=sympy.S.Complexes if plane else sympy.S.Reals),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return False
    except Exception:
        return False
    if not isinstance(roots, sympy.FiniteSet):
        return False

    if not plane:
        # each real root against the bound's exact endpoints: a root a
        # double cannot tell from an endpoint is still inside or outside
        from ..domain import exact_membership
        return all(exact_membership(r, bound) is False for r in roots)

    def number(r):
        # a root on the real line as the real number it is, else complex
        value = complex(r)
        if value.imag != 0:
            return value
        return int(value.real) if value.real.is_integer() else value.real
    try:
        return not any(domain_contains(number(r), bound) for r in roots)
    except Exception:
        return False


def _loop_proof_raise_gate(fn, facts, domain, proof: ProofResult) -> ProofResult:
    """Intent:
        A loop-shape proof, kept only when every implicit raise region
        the raise-region walk found (a non-integer `range()` argument,
        a division) provably misses the declared domain; otherwise the
        proof becomes undecided, since the closed form is silent about
        the points where the code raises. When every parameter is a
        scalar, an operation whose region the walk could not state (a
        division by a loop-built value) keeps it undecided too.
    """
    from ._fold import _cond_truth_over
    missed: list = []
    try:
        guards, _unread = _walk_with_none_exits(fn, facts, domain or {},
                                                missed_out=missed)
    except TimeoutError:
        raise
    except Exception:
        guards, missed = [], ["the raise-region pass failed"]
    if missed and not any(kind in SEQUENCE_KINDS
                          for kind in (facts.param_kinds or {}).values()):
        return ProofResult(
            "undecided",
            sketch=f"{proof.sketch}; not kept as a proof: the raise-region "
                   f"pass cannot state where the code raises at "
                   f"{missed[0]}, so a raise inside the domain is not "
                   f"ruled out",
            meta=dict(proof.meta))
    from ._partiality import ABSENT, NO_VALUE
    for cond, exc in guards:
        # a loop body's guard reads its range index, a nonnegative
        # integer at every trip
        indices = {str(sym): (0, float("inf")) for sym in cond.free_symbols
                   if isinstance(sym, sympy.Dummy) and sym.is_integer
                   and sym.is_nonnegative}
        if _cond_truth_over(cond, {**(domain or {}), **indices}) is True:
            continue
        fails = ("have no value" if exc == NO_VALUE else
                 "return a None its return type does not declare"  # :draft
                 if exc == ABSENT else f"raise {exc}")
        return ProofResult(
            "undecided",
            sketch=f"{proof.sketch}; not kept as a proof: the code may "
                   f"{fails} inside the declared domain (where "
                   f"{_cond_text(cond)}), narrow the domain to where every "
                   f"call returns, or state the raising region as its own "
                   f"raises(...) claim",
            meta=dict(proof.meta))
    return proof


_CLAIM_SIDE_SKIP_CALLS = frozenset({"d", "diff", "integrate", "Integral",
                                    "Sum", "sum", "Prod", "Product", "lim",
                                    "limit"})


def _claim_side_requirements(src: str) -> list:
    """Intent:
        The conditions under which the claim's own expression (never a
        lifted function body) has a real value: `(kind, node)` pairs
        for every divisor (`nonzero`), root or log argument (`nonneg`,
        `positive`), and `(pow, base, exponent)` for every power, read
        from the claim text. Calls that bind their own variable
        (derivatives, integrals, sums, limits) are not entered.
    """
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        return []
    out: list = []

    def walk(node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _CLAIM_SIDE_SKIP_CALLS:
            return
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                out.append(("nonzero", node.right))
            elif isinstance(node.op, ast.Pow):
                out.append(("pow", node.left, node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and len(node.args) == 1:
            if node.func.id == "sqrt":
                out.append(("nonneg", node.args[0]))
            elif node.func.id in ("log", "log10", "log2", "ln"):
                out.append(("positive", node.args[0]))
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    return out


def _claim_side_value_gate(sources, build, aux, domain, bound_context,
                           params, extensive,
                           integer_names: "set | None" = None) -> "ProofResult | None":
    """Intent:
        Whether the claim's own expression has a real value at every
        point of the domain. None when every requirement is proven (or
        none applies); a disproven ProofResult with an in-domain
        witness where one provably fails; an undecided one, whose
        sketch names the requirement, when one is not settled.

    Notes:
        A requirement over a name the domain does not bound (a bound
        variable, an aux) is not checked here. A name in
        `integer_names` (an int parameter, a domain of integers) reads
        as an integer in an exponent.
    """
    integer_names = integer_names or set()
    unsettled = None
    names = set(params)
    for src in sources:
        if not src:
            continue
        for req in _claim_side_requirements(src):
            try:
                if req[0] == "pow":
                    base = build(ast.unparse(req[1]), aux)
                    exponent = build(ast.unparse(req[2]), aux)
                    if not getattr(exponent, "is_integer", False) \
                            and hasattr(exponent, "free_symbols") \
                            and exponent.free_symbols \
                            and _integer_valued_over(exponent, integer_names):
                        # the same exponent over integer symbols, so its
                        # sign questions read it as an integer
                        swap = {sym: sympy.Dummy(str(sym), integer=True,
                                                 **({"nonnegative": True}
                                                    if sym.is_nonnegative
                                                    else {}))
                                for sym in exponent.free_symbols}
                        exponent = exponent.subs(swap)
                    if getattr(exponent, "is_integer", False) and \
                            exponent.is_nonnegative:
                        continue
                    if getattr(exponent, "is_integer", False) and \
                            exponent.is_negative:
                        checks = [(base, "!=", "nonzero")]
                    elif exponent.is_number and exponent.is_positive:
                        checks = [(base, ">=", "nonneg")]
                    else:
                        checks = [(base, ">", "positive")]
                else:
                    operand = build(ast.unparse(req[1]), aux)
                    rel = {"nonzero": "!=", "nonneg": ">=",
                           "positive": ">"}[req[0]]
                    checks = [(operand, rel, req[0])]
            except TimeoutError:
                raise
            except Exception:
                continue
            for expr, rel, kind in checks:
                if isinstance(expr, tuple) or not hasattr(expr, "free_symbols"):
                    continue
                if not {str(s) for s in expr.free_symbols} <= names:
                    continue
                if expr.is_number:
                    if (rel == "!=" and expr.is_zero is False) or \
                            (rel == ">=" and expr.is_nonnegative) or \
                            (rel == ">" and expr.is_positive):
                        continue
                try:
                    verdict = _prove_relation(expr, sympy.S.Zero, rel, domain,
                                              bound_context, params,
                                              extensive=extensive)
                except TimeoutError:
                    raise
                except Exception:
                    verdict = None
                what = {"nonzero": f"{_humanize(expr)} is never zero",
                        "nonneg": f"{_humanize(expr)} is never negative",
                        "positive": f"{_humanize(expr)} is always positive"}[kind]
                if verdict is not None and verdict.status == "proven":
                    continue
                if verdict is not None and verdict.status == "disproven" \
                        and verdict.witness:
                    return ProofResult(
                        "disproven",
                        sketch=(f"the claim's own side has no real value "
                                f"inside the declared domain: it needs "
                                f"{what}, which fails there"),
                        witness=verdict.witness,
                        meta={"mathema.claim_side_no_value": True})
                unsettled = unsettled or ProofResult(
                    "undecided",
                    sketch=(f"the claim's own side needs {what} over the "
                            f"declared domain, which is not settled"))
    return unsettled


def _try_prove_within_epsilon(fn, facts, lhs_src: str, rhs_src: str,
                              **kwargs) -> ProofResult:
    """Intent:
        `lhs ~= rhs`, which is `abs(lhs - rhs) <= ε` with ε the declared
        tolerance or else the 1e-9 default: proven when the two sides
        are equal (their difference is 0), or when the difference is
        shown to be at most ε; disproven only when the difference is
        shown to exceed ε somewhere. A proof that the sides differ
        decides nothing here.
    """
    equal = try_prove(fn, facts, lhs_src, rhs_src, "==", **kwargs)
    if equal.status == "proven":
        return ProofResult("proven",
                           sketch=f"{equal.sketch}; the two sides are equal, "
                                  f"so within ε",
                           meta=dict(equal.meta))
    within = try_prove(fn, facts, f"abs(({lhs_src}) - ({rhs_src}))", "ε",
                       "<=", **kwargs)
    if within.status in ("proven", "disproven"):
        return within
    return ProofResult("undecided",
                       sketch=f"read as abs({lhs_src} - {rhs_src}) <= ε: "
                              f"{within.sketch}",
                       meta=dict(within.meta))


def _try_prove_within_kind(fn, facts, lhs_src: str, rhs_src: str, kind,
                           **kwargs) -> ProofResult:
    """Intent:
        `lhs ~= rhs` under a tolerance kind, which is `abs(lhs - rhs) <=
        bound + floor`: proven when the two sides are equal, or when the
        difference is shown to be within the bound; disproven only when
        it is shown to exceed it somewhere. The kind's numbers enter the
        bound as literals, so they are the decimals the claim writes.
        A `{ulp: n}` bound names the float64 nearest a value, which the
        proof does not express: such a claim is proven only by equality,
        and otherwise left to the probe, which decides it exactly at
        each point.
    """
    reading = kind.reading(lhs_src, rhs_src)
    equal = try_prove(fn, facts, lhs_src, rhs_src, "==", tolerance=None,
                      **kwargs)
    if equal.status == "proven":
        return ProofResult("proven",
                           sketch=f"{equal.sketch}; the two sides are equal, "
                                  f"so within the tolerance {kind.text()}",
                           meta=dict(equal.meta))
    if kind.kind == "ulp":
        return ProofResult(
            "undecided",
            sketch=f"read as {reading}: units in the last place of a "
                   f"float64 are decided at points, not by a proof",
            meta=dict(equal.meta))
    if kind.kind == "abs":
        bound = repr(float(kind.value))
    else:
        bound = (f"{float(kind.value)!r} * max(abs({lhs_src}), "
                 f"abs({rhs_src}))")
    if kind.floor is not None:
        bound = f"{bound} + {float(kind.floor)!r}"
    within = try_prove(fn, facts, f"abs(({lhs_src}) - ({rhs_src}))", bound,
                       "<=", tolerance=None, **kwargs)
    if within.status in ("proven", "disproven"):
        return within
    return ProofResult("undecided",
                       sketch=f"read as {reading}: {within.sketch}",
                       meta=dict(within.meta))


#: the sketch's last words where the nlsat rung would have run next and
#: z3 is not installed
SMT_HINT = "install mathema[smt] to attempt a proof"


def try_prove(fn, facts, lhs_src: str, rhs_src: str, relation: str,
             domain: dict | None = None, tolerance: float | None = None,
             max_callee_depth: int = 3, extensive: bool = False,
             _split_depth: int = 0, funcs: dict | None = None,
             assumption: "list | None" = None,
             assume_defined: bool = False,
             exclude_own_guards: bool = False) -> ProofResult:
    """See `_try_prove`. A proof is kept only when every raise region
    of the functions it reads was read too: a statement the raise-region
    pass stops at could hide a raise in the domain, and a value claim is
    false wherever the code raises. `~=` is decided as `abs(lhs - rhs)
    <= ε` (see `_try_prove_within_epsilon`), or, under a tolerance kind,
    as the bound the kind states (`_try_prove_within_kind`)."""
    suspended = suspended_call_refusal(fn)
    if suspended is not None:
        return ProofResult("unliftable", sketch=suspended)
    from .._tolerance import ToleranceKind, bare
    if isinstance(tolerance, ToleranceKind):
        if relation != "~=":
            bare(tolerance, f"a {relation} proof")
        return _try_prove_within_kind(
            fn, facts, lhs_src, rhs_src, tolerance, domain=domain,
            max_callee_depth=max_callee_depth, extensive=extensive,
            _split_depth=_split_depth, funcs=funcs, assumption=assumption,
            assume_defined=assume_defined,
            exclude_own_guards=exclude_own_guards)
    if relation == "~=":
        return _try_prove_within_epsilon(
            fn, facts, lhs_src, rhs_src, domain=domain, tolerance=tolerance,
            max_callee_depth=max_callee_depth, extensive=extensive,
            _split_depth=_split_depth, funcs=funcs, assumption=assumption,
            assume_defined=assume_defined,
            exclude_own_guards=exclude_own_guards)
    notes: dict = {}
    result = _try_prove(fn, facts, lhs_src, rhs_src, relation, domain,
                        tolerance, max_callee_depth, extensive, _split_depth,
                        funcs, assumption, assume_defined, _walk_notes=notes,
                        exclude_own_guards=exclude_own_guards)
    if result.status == "proven" and notes.get("claim_side"):
        return ProofResult(
            "undecided",
            sketch=(f"{result.sketch}; not kept as a proof: "
                    f"{notes['claim_side']}"),
            meta=dict(result.meta))
    if result.status == "proven" and notes.get("unread") and not assume_defined:
        return ProofResult(
            "undecided",
            sketch=(f"{result.sketch}; not kept as a proof: the raise-region "
                    f"pass stops at {notes['unread']}, so a raise inside the "
                    "domain is not ruled out"),
            meta=dict(result.meta))
    empty = _empty_sequence_raise(fn, facts, lhs_src, rhs_src, domain,
                                  assumption)
    if empty is not None:
        return empty
    if result.status == "proven":
        region = _complex_value_region(fn, facts, lhs_src, rhs_src, domain)
        if region is not None:
            return ProofResult(
                "undecided",
                sketch=(f"{result.sketch}; not kept as a proof: f returns a "
                        f"complex number where {region} (a fractional power "
                        f"of a negative base), which the declared domain "
                        f"does not exclude, and the proof reads f as real"),
                meta=dict(result.meta))
        kink = _derivative_kink(fn, facts, lhs_src, rhs_src, domain)
        if kink is not None:
            return ProofResult(
                "undecided",
                sketch=(f"{result.sketch}; not kept as a proof: f is not "
                        f"differentiable where {kink}, which the declared "
                        f"domain does not exclude"),
                meta=dict(result.meta))
    return result


def _calls_f_at_its_parameters(facts, lhs_src: str, rhs_src: str) -> bool:
    """Whether every call to f in the claim passes f's own parameters,
    in order."""
    for src in (lhs_src, rhs_src):
        try:
            tree = ast.parse(src or "0", mode="eval")
        except SyntaxError:
            return False
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                    and n.func.id == "f" and [getattr(a, "id", None)
                                              for a in n.args] != list(facts.params):
                return False
    return True


def _complex_value_region(fn, facts, lhs_src: str, rhs_src: str,
                          domain) -> "str | None":
    """The first region where f returns a complex number (a fractional
    power of a negative base) that the declared domain does not
    exclude, as text; None when there is none."""
    from ._partiality import partiality_walk
    regions: list = []
    try:
        partiality_walk(fn, facts, domain or {}, complex_out=regions)
    except TimeoutError:
        raise
    except Exception:
        return None
    regions = [r for r in regions if r is not sympy.false]
    if not regions:
        return None
    if not _calls_f_at_its_parameters(facts, lhs_src, rhs_src):
        return _cond_text(regions[0])
    from ._fold import _cond_truth_over
    for region in regions:
        if _cond_truth_over(region, domain or {}) is not True:
            return _cond_text(region)
    return None


def _first_axis_length(seq, axis=0):
    """`dim(seq)` and `dim(seq, 0)` of a plain list, its length."""
    if axis != 0:
        raise ValueError("only the first axis of a list has a length")
    return len(seq)


#: whether a proof is judged at every sequence length the claim admits
#: (the empty list, two lengths that differ, a length too short for a
#: literal index); off while a family claim whose statement asks about
#: agreement or accuracy rather than a value is adjudicated
_JUDGE_LENGTHS: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "mathema_judge_lengths", default=True)


@contextlib.contextmanager
def lengths_unjudged():
    """Within the block, proofs are not judged at the sequence lengths
    their claim admits (see `_JUDGE_LENGTHS`)."""
    token = _JUDGE_LENGTHS.set(False)
    try:
        yield
    finally:
        _JUDGE_LENGTHS.reset(token)


def lengths_judged() -> bool:
    return _JUDGE_LENGTHS.get()


def length_admitted(name: str, k: int, domain, assumption,
                    shapes: "dict | None" = None) -> "bool | None":
    """Intent:
        Whether the claim admits the sequence `name` at length `k`: True
        when its binding and every premise that reads `name` hold for a
        list of that length, False when the binding or a premise
        excludes it, None when a premise reads more than this one
        sequence and so cannot be read at `k` alone.

    Notes:
        A value claim is over non-empty sequences: an unbound sequence
        and one over a dimension name (`x in R^n`, `Shape("n")`) admit
        every length from one; an unbound one admits the empty list only
        where a premise reads the sequence's length and holds at zero
        (`assuming len(x) == 0`), a space never (`R^n` means n >= 1); what f does with an empty list the claim does not
        name is the empty-input line's question (`empty_input_line`). A
        fixed length (`R^3`) admits only itself, and a dimension name
        the claim binds to whole numbers (`n in [2, 5] subset Z`) admits
        those. A premise with no value at the list (`max(x) > 0` at the
        empty list) excludes it.
    """
    import re

    from .._shapes import dims_of, fixed_size
    from ..domain import domain_contains
    domain = domain or {}
    dims = dims_of(domain.get(name)) or dims_of((shapes or {}).get(name))
    if dims and k == 0:
        # a space (`R^n`, `Shape("n")`) has at least one entry on each axis
        return False
    if dims:
        size = fixed_size(dims[0])
        if size is not None and size != k:
            return False
        token = domain.get(dims[0]) if size is None else None
        if token is not None:
            try:
                if not domain_contains(float(k), token):
                    return False
            except Exception:
                return None
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    reading = [(lhs, rel, rhs) for lhs, rel, rhs in assumption or ()
               if pattern.search(f"{lhs} {rhs}")]
    if k == 0 and not reading:
        return False
    return _premises_hold(reading, {name: [0.0] * k})


class _NoValue(Exception):
    """A premise part with no value at the point."""


class _CannotTell(Exception):
    """A premise part that cannot be evaluated here."""


def _premises_hold(assumption, point: dict) -> "bool | None":
    """Whether every `assuming` conjunct holds at `point`: False when one
    fails or has no value there (an index past the end, the maximum of
    an empty list, a statistic that is nan), None when one cannot be
    evaluated here. A conjunct joined by `or` holds when one of its
    alternatives does, read as Python reads it
    (`conjecture.premise_link_holds`); a part it reaches that has no
    value makes it False, and one that cannot be evaluated makes it
    None."""
    from ..conjecture import UnreadPremise, premise_link_holds
    ops = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
           "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b,
           "<": lambda a, b: a < b, ">": lambda a, b: a > b}
    from .._exact_premises import premise_functions
    from .._linalg_eval import FUNCTIONS
    # the claim's own premise vocabulary (`std(xs, ddof=1) > 0`), with a
    # list's length read by len and dim
    env = {**premise_functions(FUNCTIONS), "len": len,
           "dim": _first_axis_length, **point}

    def part_holds(lhs, rel, rhs):
        if rel not in ops:
            raise _CannotTell
        try:
            lv = eval(compile(str(lhs), "<premise>", "eval"),
                      {"__builtins__": {}}, env)
            rv = eval(compile(str(rhs), "<premise>", "eval"),
                      {"__builtins__": {}}, env)
            return bool(ops[rel](lv, rv))
        except (IndexError, ValueError, ZeroDivisionError):
            raise _NoValue from None
        except Exception:
            raise _CannotTell from None
    answer: "bool | None" = True
    for lhs, rel, rhs in assumption or ():
        if rel == "or":
            try:
                if not premise_link_holds(str(lhs), rel, str(rhs),
                                          part_holds):
                    return False
            except _NoValue:
                return False
            except (_CannotTell, UnreadPremise):
                answer = None
            continue
        if rel not in ops:
            answer = None
            continue
        try:
            lv = eval(compile(str(lhs), "<premise>", "eval"),
                      {"__builtins__": {}}, env)
            rv = eval(compile(str(rhs), "<premise>", "eval"),
                      {"__builtins__": {}}, env)
            holds = ops[rel](lv, rv)
        except (IndexError, ValueError, ZeroDivisionError):
            return False
        except Exception:
            answer = None
            continue
        if not holds:
            return False
    return answer


def _empty_sequence_raise(fn, facts, lhs_src: str, rhs_src: str, domain,
                          assumption) -> "ProofResult | None":
    """Intent:
        A disproof with an executed witness when the claim admits the
        empty list for a sequence parameter (see `length_admitted`: an
        unbound list does), the claim calls f at its own parameters,
        and f raises when called with the empty list there; an
        undecided result when f raises but the claim calls it at other
        arguments, or its premises may admit the empty list; None
        otherwise.

    Notes:
        A fold's closed form has a value at length zero (the initial
        value, or a sum over nothing), while the code may read
        `xs[0]` or divide by `len(xs)` and raise. The other arguments
        are drawn from the declared domain.
    """
    import random

    from ..probing import _synth
    from ._seq_common import _length_ties, signature_shapes
    if not lengths_judged():
        return None
    shapes = signature_shapes(fn)
    seqs = [p for p in facts.params
            if facts.param_kinds.get(p) in SEQUENCE_KINDS]
    bound_admits = {p: length_admitted(p, 0, domain, assumption, shapes)
                    for p in seqs}
    ties = _length_ties(seqs, domain, assumption, shapes)
    targets = [p for p in seqs if bound_admits[p] is not False
               and length_admitted(p, 0, domain, assumption,
                                   shapes) is not False]
    if not targets:
        return None
    identity, calls_f = True, False
    for src in (lhs_src, rhs_src):
        try:
            tree = ast.parse(src or "0", mode="eval")
        except SyntaxError:
            return None
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                    and n.func.id == "f":
                calls_f = True
                if [getattr(a, "id", None) for a in n.args] \
                        != list(facts.params):
                    identity = False
    if not calls_f:
        # a claim that never calls f has a value wherever f raises
        return None
    rng = random.Random(0)
    admitted: dict = {}
    for target in targets:
        # every sequence the claim ties to the target's length is empty
        # with it, and the point must satisfy the claim's premises
        group = {p for p in seqs if ties[p] == ties[target]}
        if any(bound_admits[p] is False for p in group):
            continue
        args = None
        for _attempt in range(8):
            drawn: list = []
            for p in facts.params:
                if p in group:
                    drawn.append([])
                    continue
                kind = facts.param_kinds.get(p, "float")
                try:
                    drawn.append(_synth(kind, rng, (domain or {}).get(p)))
                except Exception:
                    return None
            held = _premises_hold(assumption, dict(zip(facts.params, drawn)))
            if held is False:
                continue
            args = drawn
            admitted[target] = (None if held is None or any(
                bound_admits[p] is None for p in group) else True)
            break
        if args is None:
            continue
        try:
            _exits.call(fn, *args)
        except Exception as e:
            exc = _exits.exception_name(e)
        else:
            continue
        where = ", ".join(f"{p} = {a!r}" for p, a in zip(facts.params, args))
        if admitted[target] is None:
            return ProofResult(
                "undecided",
                sketch=f"f raises {exc} on the empty list ({where}), which "
                       f"the claim may admit for {target}; state it: "
                       f"assuming len({target}) >= 1")
        if not identity:
            from .._empty_input import claim_calls
            called = next((c for c in claim_calls(
                fn, (lhs_src, rhs_src), dict(zip(facts.params, args)))
                if c[2]), None)
            if called is not None:
                call_text, call_args, call_exc, _result = called
                at = ", ".join(f"{p} = {v!r}" for p, v in call_args.items())
                return ProofResult(
                    "disproven",
                    sketch=f"the claim calls {call_text}, and f raises "
                           f"{_exits.exception_name(call_exc)} at {at}, an empty list the claim "
                           f"admits, so the claim has no value there; "
                           f"narrow it with assuming len({target}) >= 1",
                    counterexample=at,
                    witness=dict(call_args),
                    meta={"mathema.witness_executed": True})
            return ProofResult(
                "undecided",
                sketch=f"f raises {exc} on the empty list the claim admits "
                       f"for {target} ({where}), and the claim calls f at "
                       f"other arguments; state it: assuming len({target}) "
                       f">= 1")
        return ProofResult(
            "disproven",
            sketch=f"f raises {exc} at {where}, an empty list the claim "
                   f"admits, so the claim has no value there; narrow it "
                   f"with assuming len({target}) >= 1, or state the raising "
                   f"case as its own raises(...) claim",
            counterexample=where,
            witness=dict(zip(facts.params, args)),
            meta={"mathema.witness_executed": True})
    return None


def _mismatch_raise(fn, lhs_src: str, rhs_src: str, pair: tuple, domain,
                    assumption, shapes) -> "ProofResult | None":
    """Intent:
        A disproof with an executed witness when the claim admits the
        two sequences of `pair` at different lengths, calls f at its
        own parameters, and f raises there: each is drawn at a length
        its binding admits (two and one element, then the reverse),
        every other argument from its declared domain, at a point the
        claim's premises hold. None otherwise.
    """
    import random

    from ..analysis import effective_facts
    from ..probing import _synth
    from ._seq_common import _length_ties
    try:
        facts = effective_facts(fn)
    except Exception:
        return None
    for src in (lhs_src, rhs_src):
        try:
            tree = ast.parse(src or "0", mode="eval")
        except SyntaxError:
            return None
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                    and n.func.id == "f" and [getattr(a, "id", None)
                                              for a in n.args] != list(facts.params):
                return None
    seqs = [p for p in facts.params
            if facts.param_kinds.get(p) in SEQUENCE_KINDS]
    ties = _length_ties(seqs, domain, assumption, shapes)
    a, b = pair
    rng = random.Random(0)
    for la, lb in ((2, 1), (1, 2)):
        if length_admitted(a, la, domain, None, shapes) is False \
                or length_admitted(b, lb, domain, None, shapes) is False:
            continue
        for _attempt in range(8):
            args: list = []
            for p in facts.params:
                if ties.get(p) is not None and ties.get(p) == ties.get(a):
                    args.append([float(k + 1) for k in range(la)])
                elif ties.get(p) is not None and ties.get(p) == ties.get(b):
                    args.append([float(k + 1) for k in range(lb)])
                else:
                    try:
                        args.append(_synth(facts.param_kinds.get(p, "float"),
                                           rng, (domain or {}).get(p)))
                    except Exception:
                        return None
            if _premises_hold(assumption, dict(zip(facts.params, args))) \
                    is not True:
                continue
            try:
                _exits.call(fn, *args)
            except Exception as e:
                where = ", ".join(f"{p} = {v!r}"
                                  for p, v in zip(facts.params, args))
                return ProofResult(
                    "disproven",
                    sketch=f"f raises {_exits.exception_name(e)} at {where}, where "
                           f"the claim admits {a} and {b} of different "
                           f"lengths, so the claim has no value there; bind "
                           f"both over one length (for {a} in R^n, {b} in "
                           f"R^n) or state it: assuming len({a}) == len({b})",
                    counterexample=where,
                    witness=dict(zip(facts.params, args)),
                    meta={"mathema.witness_executed": True})
            break
    return None


def _derivative_kink(fn, facts, lhs_src: str, rhs_src: str,
                     domain) -> "str | None":
    """Intent:
        For a claim that differentiates f over its domain (a `d(...)`
        with no evaluation point), the first point where f itself may
        not be differentiable that the declared domain does not
        exclude, as text; None when there is none or the claim has no
        such derivative.

    Notes:
        Read off f's unpruned lift over plain real symbols: the lift a
        proof uses can be pruned to one branch by the domain, or have
        the domain's sign facts baked into its symbols (`Abs(x)` read
        as `-x` on `[-1, 0]`), and either hides a kink on the domain's
        boundary. When f is called at anything but its own parameters,
        a kink anywhere is enough to decline.
    """
    free_d, identity_calls = False, True
    for src in (lhs_src, rhs_src):
        try:
            tree = ast.parse(src or "0", mode="eval")
        except SyntaxError:
            return None
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
                continue
            if n.func.id == "d" and not any(
                    isinstance(a, ast.Name) and a.id == _D_AT_SENTINEL
                    for a in n.args):
                free_d = True
            if n.func.id == "f" and [getattr(a, "id", None)
                                     for a in n.args] != list(facts.params):
                identity_calls = False
    if not free_d:
        return None
    try:
        raw = lift(fn, facts)
        if raw is None and facts.branch_count:
            raw = lift_piecewise(fn, facts)
            if raw is not None and raw.kind != "value":
                raw = None
    except TimeoutError:
        raise
    except Exception:
        raw = None
    if raw is None or isinstance(raw.expr, tuple) \
            or not hasattr(raw.expr, "free_symbols"):
        return None
    loci = _kink_loci(raw.expr, list(raw.params.values()))
    if not loci:
        return None
    if not identity_calls:
        return _cond_text(loci[0])
    return _kink_in_domain(loci, domain or {})


def _names_of_function_under_test(funcs: "dict | None", fn) -> set:
    """Intent:
        The names in `funcs` bound to `fn` itself (by identity, or to
        the function a wrapper of it wraps).
    """
    import inspect

    def inner(g):
        try:
            return inspect.unwrap(g)
        except ValueError:
            return g
    target = inner(fn)
    return {g for g, v in (funcs or {}).items() if v is fn or inner(v) is target}


def _calls_as_f(src: str, names: set) -> str:
    """Intent:
        `src` with every call to one of `names` spelled as a call to
        `f`, the rest of the text as written.
    """
    if not src:
        return src
    tree = ast.parse(src, mode="eval")
    changed = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in names:
            node.func.id = "f"
            changed = True
    return ast.unparse(tree) if changed else src


def _try_prove(fn, facts, lhs_src: str, rhs_src: str, relation: str,
               domain: dict | None = None, tolerance: float | None = None,
               max_callee_depth: int = 3, extensive: bool = False,
               _split_depth: int = 0, funcs: dict | None = None,
               assumption: "list | None" = None,
               assume_defined: bool = False,
               _walk_notes: dict | None = None,
               exclude_own_guards: bool = False) -> ProofResult:
    """Attempt a symbolic proof of `lhs <relation> rhs` over the function's
    lifted body, honoring a declared domain as sympy assumptions.

    `==` (or its `~=` alias, see grammar.py: `≈`/`\approx` normalize to
    `~=` rather than `==` only so to_latex() can still render `\approx`;
    proof-wise they are the same claim) is decided by simplifying the
    difference to 0 (falling back to sympy's `.equals()`, which also
    tries numeric sampling internally for cases plain simplification
    can't close). `<=`/`>=` are decided by the sign of the difference
    under the domain's assumptions. Anything sympy can't settle comes
    back `undecided`, never a false `proven`. `!=` is not attempted here
    at all, conjecture.py's derive dispatch reports it `skipped`
    before try_prove is ever called.

    `ε`/`eps`/`epsilon`, if they appear anywhere in the law text, resolve
    to the claim's own declared `tolerance` rather than becoming a free
    variable; `abs(f(x) - g(x)) <= ε` then reads exactly like the
    mathematical convention it's borrowed from.

    `max_callee_depth` is forwarded to lift()/lift_conditioned(); see
    lift()'s own docstring for what it controls (inlining a call to a
    plain function this one calls, e.g. a small local helper). `domain`
    is also forwarded to lift() itself now, not just lift_conditioned()
   ; lift()'s own gate for *this* function is unaffected by it; it
    only lets a callee's own branch resolve via a domain derived from
    this claim's domain (see lift()'s docstring).

    `extensive` widens the case-split fallback's own wall-clock cap
    (see `_try_case_split`) when an ordinary proof attempt comes back
    undecided. Default `False`.

    `funcs` binds a multi-function claim's auxiliary callables
    ({"g": <function>, ...}): each is lifted to its own closed form up
    front, and the law's calls to it substitute positionally exactly
    like `f(...)` does. A bound function that doesn't lift makes the
    whole claim unliftable, with the blocking function named.

    `assumption` is an interpreted `assuming` clause as a list of
    (lhs_src, relation, rhs_src) conjuncts: each strengthens ask()'s
    context and lets a raise guard be excluded when the assumed region
    provably avoids it, the claim then quantifies only where every
    conjunct holds."""
    smt_hint = False
    aliases = _names_of_function_under_test(funcs, fn)
    if aliases:
        # the function under test called by its own name is `f`: one
        # lift, one set of raise guards, and a bundled parameter
        # substitutes the same way
        funcs = {g: v for g, v in (funcs or {}).items() if g not in aliases}
        lhs_src = _calls_as_f(lhs_src, aliases)
        rhs_src = _calls_as_f(rhs_src, aliases)
        if assumption:
            assumption = [(_calls_as_f(a, aliases), rel, _calls_as_f(b, aliases))
                          for a, rel, b in assumption]
    lifted = lift(fn, facts, max_callee_depth=max_callee_depth, domain=domain)
    piecewise_hint = None
    piecewise_guards: list = []
    route_mechanism: str | None = None
    aux_funcs_lifted: dict = {}
    aux_funcs_guards: dict = {}
    seq_transforms: dict = {}
    if funcs:
        # a multi-function claim: every bound function (g, budget_line,
        # ...) lifts to its own closed form up front, so the law's
        # calls to it substitute exactly like f's own do. Any one of
        # them refusing names itself specifically, the claim's
        # verdict must say which function blocked it and why.
        from ..analysis import effective_facts
        from ._seq_common import transform_bindings
        seq_transforms = transform_bindings(funcs)
        for gname in sorted(funcs):
            if gname in seq_transforms:
                # a registered elementwise transform composes through
                # a fold's closed form structurally; it never needs a
                # lift of its own
                continue
            gfn = funcs[gname]
            gqual = getattr(gfn, "__qualname__", None) or repr(gfn)
            try:
                gfacts = effective_facts(gfn)
            except TimeoutError:
                raise
            except Exception as e:
                return ProofResult("unliftable", sketch=f"bound function "
                                   f"{gname} ({gqual}): {e}")
            if gfacts.tree is None:
                # injected facts state the function's parameters and
                # form without a Python body, so there is nothing to lift
                return ProofResult("unliftable", sketch=f"bound function "
                                   f"{gname} ({gqual}) is not derivable: its "
                                   f"injected facts (form {gfacts.form}) "
                                   f"carry no body to lift")
            glift = lift(gfn, gfacts, max_callee_depth=max_callee_depth)
            conditioned_guards: list = []
            if glift is None:
                # a guarded (or branchy, or loopy-and-branchy) bound
                # function: the full piecewise lift is valid at ANY
                # argument, exactly what a call site with a computed
                # argument needs, and its raise regions gate the
                # claim through the same reachability machinery f's
                # own do. The domain-pruned conditioned lift remains
                # the fallback for shapes the piecewise walk declines.
                try:
                    g_pw = lift_piecewise(gfn, gfacts)
                except TimeoutError:
                    raise
                except Exception:
                    g_pw = None
                if g_pw is not None and g_pw.kind == "value":
                    glift = _adopt_piecewise(g_pw)
                    conditioned_guards = list(g_pw.raise_guards or [])
            if glift is None and gfacts.loops and not gfacts.recursion \
                    and not any(k in SEQUENCE_KINDS
                                for k in gfacts.param_kinds.values()):
                # a branch-free scalar loop body closes through the sum
                # machinery to a plain expression; what lets a
                # Sum(...) in the claim wrap a loop-lifted bound call
                from ._normalize import normalized_body
                from ._sum import closed_loop_region
                try:
                    g_params, g_aggregate = _bind_params(gfn, gfacts)
                    g_expr = closed_loop_region(
                        gfn, gfacts, normalized_body(gfn, gfacts),
                        dict(g_params))
                except TimeoutError:
                    raise
                except Exception:
                    g_expr = None
                if g_expr is not None and not isinstance(g_expr, tuple):
                    glift = Lifted(expr=g_expr, params=g_params,
                                   sig_params=list(gfacts.params),
                                   aggregate=g_aggregate)
            if glift is None:
                g_domain = {gp: (domain or {})[gp] for gp in gfacts.params
                            if gp in (domain or {})}
                try:
                    g_cond = lift_conditioned(gfn, gfacts, g_domain,
                                              max_callee_depth=max_callee_depth)
                except TimeoutError:
                    raise
                except Exception:
                    g_cond = None
                if g_cond is not None and g_cond.kind == "value" \
                        and g_cond.expr is not None:
                    glift = Lifted(expr=g_cond.expr, params=g_cond.params,
                                   sig_params=g_cond.sig_params,
                                   aggregate=g_cond.aggregate,
                                   opaque=g_cond.opaque)
                    conditioned_guards = list(g_cond.raise_guards or [])
            if glift is None:
                from ..inventory import unliftable_summary
                try:
                    summary = unliftable_summary(gfn)
                except TimeoutError:
                    raise
                except Exception:
                    summary = None
                return ProofResult("unliftable", sketch=f"bound function "
                                   f"{gname} ({gqual}) is not derivable"
                                   + (f", {summary}" if summary else
                                      " in v1: contains a loop, branch, "
                                      "recursion, or a non-scalar parameter"))
            aux_funcs_lifted[gname] = glift
            # a bound function's own raise regions gate the claim
            # exactly like f's do; without this, derive could prove
            # an identity probe falsifies at g's first raising sample
            try:
                g_guards, g_unread = _walk_with_none_exits(gfn, gfacts)
                g_guards = list(g_guards)
            except TimeoutError:
                raise
            except Exception:
                g_guards, g_unread = [], "raise-region pass failed"
            if g_unread and _walk_notes is not None:
                _walk_notes.setdefault("unread", f"{gname} {g_unread}")
            g_guards.extend(conditioned_guards)
            if g_guards:
                aux_funcs_guards[gname] = g_guards
    if lifted is None and facts.branch_count:
        # branch-free lifting failed specifically because of a branch,
        # see if the declared domain settles which side is taken. Only a
        # "value" result is usable for a relation claim; "raises" (the
        # domain-determined path doesn't return at all) leaves `lifted`
        # None, same unliftable report as today.
        conditioned = lift_conditioned(fn, facts, domain or {}, max_callee_depth=max_callee_depth)
        if conditioned is None:
            # an UNDECLARED parameter can still be pinned down by the
            # claim's own calls: f(a, a) bounds the second slot by the
            # first parameter's declared range. Augment and retry; the
            # per-call gate below still validates every call against
            # the augmented pruning.
            augmented = _augment_domain_from_calls(fn, facts, lhs_src, rhs_src,
                                                   domain or {})
            if augmented is not None:
                conditioned = lift_conditioned(fn, facts, augmented,
                                               max_callee_depth=max_callee_depth)
                if conditioned is not None:
                    domain = dict(domain or {})
                    for name, bound in augmented.items():
                        domain.setdefault(name, bound)
        if conditioned is not None and conditioned.kind == "value" \
                and not _pruned_lift_valid_for_calls(
                    fn, facts, lhs_src, rhs_src, domain or {}, conditioned,
                    max_callee_depth,
                    _guard_relevant_params(facts, conditioned.params)):
            # the pruned body baked in ONE branch, chosen for the
            # declared domain, substituting it into a call whose
            # argument may leave that domain (f(-x), f(x + c)) would
            # evaluate the wrong branch, a confidently wrong verdict.
            # The full piecewise lift, valid at any argument, takes
            # over when the body's shape allows it.
            conditioned = lift_piecewise(fn, facts)
            piecewise_lift = conditioned is not None
            if conditioned is not None:
                piecewise_guards = conditioned.raise_guards
        else:
            piecewise_lift = False
        if conditioned is not None and conditioned.kind == "value":
            _display = _display_value(conditioned.expr)
            from ..grammar import render_canonical
            lifted = Lifted(expr=conditioned.expr, params=conditioned.params,
                            sig_params=conditioned.sig_params,
                            aggregate=conditioned.aggregate,
                            unicode=render_canonical(_display)[0],
                            latex=sympy.latex(_display), opaque=conditioned.opaque,
                            branch_complete=piecewise_lift)
    if lifted is None and facts.recursion and not facts.loops:
        # a self-recursive body: see if it's a linear recurrence rsolve
        # can close exactly (fibonacci, doubling, an additive
        # accumulator). The lift is the full piecewise closed form,
        # exact at every integer where the function terminates, so
        # the same raise-region and branch-complete machinery as the
        # piecewise lift applies unchanged.
        from ._recurrence import lift_recurrence
        rec = lift_recurrence(fn, facts)
        if rec is not None:
            gate, closed_only = _recurrence_domain_gate(lhs_src, rhs_src, rec,
                                                        domain or {})
            if gate is not None:
                return gate
            if closed_only:
                # every call argument provably stays at or above the
                # closed form's first valid index, so the bare closed
                # form substitutes; the boundary branches would only
                # leave conditions the deciders can't settle
                rec = replace(rec, expr=rec.recurrence["closed"])
            piecewise_guards = rec.raise_guards
            route_mechanism = "recurrence:rsolve"
            _display = _display_value(rec.expr)
            from ..grammar import render_canonical
            lifted = Lifted(expr=rec.expr, params=rec.params,
                            sig_params=rec.sig_params, aggregate=rec.aggregate,
                            unicode=render_canonical(_display)[0],
                            latex=sympy.latex(_display), opaque=rec.opaque,
                            branch_complete=True)
    if lifted is None and facts.loops:
        # branch-free/loop-free lifting failed specifically because of a
        # loop, see if it's the one recognized linear-fold shape
        # instead. Only tried once lift()/lift_conditioned() have both
        # already failed, same "widen, never replace" pattern as the
        # branch-pruning fallback above. If the fold shape declines
        # (not just its own claim-parsing), fall further to the more
        # general "pure sum" recognizer, nested loops, multiple
        # sequential accumulator loops, non-affine-but-purely-additive
        # updates, and a dot product recognized directly from loop
        # structure, not only via a literal np.dot(...) call. Both are
        # routed through the claim-family registry (mathema.families),
        # exactly like the dot-product shape below, so a registered
        # replacement family takes over automatically; the direct
        # try_prove_* calls are the safety-net default if nothing is
        # registered.
        def _loop_shape_result():
            from ._seq_common import _ACTIVE_TRANSFORMS
            token = _ACTIVE_TRANSFORMS.set(seq_transforms or None)
            try:
                return _loop_shape_dispatch()
            finally:
                _ACTIVE_TRANSFORMS.reset(token)

        def _loop_shape_dispatch():
            fold_family = families.families().get("linear_fold")
            if fold_family is not None and families._handles(fold_family, fn, facts, ""):
                derive_route = families._routes_of(fold_family).get("derive")
                if derive_route is not None:
                    return families._call_derive(
                        derive_route, fn, facts, lhs_src, rhs_src, relation,
                        domain=domain, tolerance=tolerance,
                        assumption=assumption)
            elif fold_family is None and lift_fold(fn, facts) is not None:
                return try_prove_fold(fn, facts, lhs_src, rhs_src, relation,
                                      domain=domain, tolerance=tolerance,
                                      assumption=assumption)
            sum_family = families.families().get("general_sum")
            if sum_family is not None and families._handles(sum_family, fn, facts, ""):
                derive_route = families._routes_of(sum_family).get("derive")
                if derive_route is not None:
                    return families._call_derive(
                        derive_route, fn, facts, lhs_src, rhs_src, relation,
                        domain=domain, tolerance=tolerance,
                        assumption=assumption)
            return try_prove_sum(fn, facts, lhs_src, rhs_src, relation,
                                 domain=domain, tolerance=tolerance,
                                 assumption=assumption)

        from ._coupled import lift_coupled
        coupled = lift_coupled(fn, facts)
        if coupled is not None:
            # two linearly coupled accumulators closed to exact
            # algebra: from here the ordinary proof path treats it
            # like any lift
            lifted = coupled
        else:
            seq_result = _loop_shape_result()
            if seq_result.status == "proven":
                seq_result = _loop_proof_raise_gate(fn, facts, domain,
                                                    seq_result)
            if seq_result.status not in ("unliftable", "undecided") \
                    or not facts.branch_count:
                return seq_result
            # every loop shape declined AND the body has real branches:
            # the branches-around-loops read, each branch region
            # closed by the loop machinery, the whole function one
            # ordered Piecewise, plain symbols (branch_complete), raise
            # regions gated like any other guard. Falls back to the
            # loop shapes' own diagnosis when the piecewise read
            # declines too.
            pw = lift_piecewise(fn, facts)
            if pw is None or pw.kind != "value":
                return seq_result
            piecewise_guards = pw.raise_guards
            lifted = _adopt_piecewise(pw)
    if lifted is None and not facts.loops and sum(
            1 for k in facts.param_kinds.values() if k in SEQUENCE_KINDS) == 2:
        # no loop at all, but exactly two sequence-typed parameters,
        # see if the whole body is the one recognized dot-product shape.
        # Independent of the loop-fold fallback above (this function has
        # no loop in the first place), not a further extension of it.
        # Routed through the claim-family registry (mathema.families)
        # rather than calling try_prove_dot directly, so a registered
        # replacement family takes over automatically; try_prove_dot
        # itself is the safety-net default if nothing is registered.
        dot_family = families.families().get("dot_product")
        if dot_family is not None and families._handles(dot_family, fn, facts, ""):
            derive_route = families._routes_of(dot_family).get("derive")
            if derive_route is not None:
                return families._call_derive(
                    derive_route, fn, facts, lhs_src, rhs_src, relation,
                    domain=domain, tolerance=tolerance,
                    assumption=assumption)
        return try_prove_dot(fn, facts, lhs_src, rhs_src, relation,
                             domain=domain, tolerance=tolerance,
                             assumption=assumption)
    if lifted is None:
        branch_sketch = _branch_pruning_sketch(fn, facts)
        if branch_sketch is not None:
            # before reporting the undecided guard, try the multi-line-
            # definition reading: split the domain at the guard's own
            # boundaries and prove each piece separately.
            split = _try_domain_split(fn, facts, lhs_src, rhs_src, relation,
                                      domain or {}, tolerance,
                                      max_callee_depth, extensive, _split_depth,
                                      funcs=funcs, assumption=assumption,
                                      assume_defined=assume_defined,
                                      exclude_own_guards=exclude_own_guards)
            if split is not None:
                return split
            # the last lifting resort: the full piecewise form, every
            # branch with its own symbolic guard, decidable when the
            # claim's own structure (a pin, a call argument) resolves
            # the conditions the domain alone couldn't.
            pw = lift_piecewise(fn, facts)
            if pw is not None and pw.kind == "value":
                piecewise_hint = branch_sketch
                piecewise_guards = pw.raise_guards
                lifted = _adopt_piecewise(pw)
            else:
                return ProofResult("unliftable", sketch=f"branch pruning couldn't "
                                   f"settle this under the declared domain: {branch_sketch}")
        # the generic catch-all used to name four possible causes in one
        # breath; derivability_report() knows which one actually fired,
        # so the sketch says so, as the LIKELY reason (the first
        # blocking construct found; the root cause can sit deeper), with
        # one plain help sentence. Full depth stays in --deriv-report.
        pw = lift_piecewise(fn, facts) if facts.branch_count else None
        if pw is not None and pw.kind == "value":
            piecewise_guards = pw.raise_guards
            lifted = _adopt_piecewise(pw)
        else:
            from ..inventory import unliftable_summary
            try:
                summary = unliftable_summary(fn)
            except TimeoutError:
                raise
            except Exception:
                summary = None
            sketch = "function body is not derivable"
            if facts.tree is None:
                sketch = ("function body could not be read: a builtin "
                          "or compiled function has no Python source")
            elif summary:
                sketch = f"{sketch}, {summary}"
            else:
                sketch = (f"{sketch} in v1: contains a loop, branch, recursion, "
                          "or a non-scalar parameter")
            return ProofResult("unliftable", sketch=sketch)

    # implicit raise regions, math.sqrt of a negative, division by
    # zero, join whatever explicit guards the lift itself found: the
    # standard library's partiality is a raise like any other, and the
    # same pedantic raise-region verdict below adjudicates both
    # the first `own_count` guards are f's own explicit raise branches
    own_count = len(piecewise_guards)
    try:
        implicit, unread = _walk_with_none_exits(fn, facts, domain or {})
    except TimeoutError:
        raise
    except Exception:
        implicit, unread = [], "raise-region pass failed"
    if unread and _walk_notes is not None:
        _walk_notes.setdefault("unread", f"{fn.__name__} {unread}")
    if implicit:
        piecewise_guards = list(piecewise_guards) + implicit
    if lifted is not None:
        real_only = _real_only_guards(lifted.expr, domain or {})
        if real_only:
            piecewise_guards = list(piecewise_guards) + real_only

    # Domain assumptions (e.g. sigma declared nonnegative) must be baked
    # into the symbols *before* the law is parsed, not substituted into
    # the result afterward: an operation like integrate()/lim()/d() needs
    # the assumption while it's computing, not just at the final
    # comparison; substituting only at the end is too late for sympy to
    # e.g. resolve sign(sigma) mid-integration, and can surface as an
    # opaque internal error rather than a clean proof or "undecided".
    # A strictly positive lower bound gets the strictly-positive assumption,
    # not merely nonnegative: `nonnegative=True` still admits 0, which is
    # enough ambiguity that some operations (a Gaussian's normalizing
    # integral, notably) can't resolve internally and fall back to an
    # unevaluated Piecewise instead of the clean closed form a declared
    # `sigma in [1e-6, ...]` domain actually promises. See
    # _domain_assumptions() for the actual construction (shared with
    # try_prove_fold()'s own use of it).
    domain = domain or {}
    # the premise is part of the region, so it tightens the box before
    # the symbols are built; afterwards is too late, since a symbol's
    # sign assumptions are fixed at creation and the interval rung
    # reads the box, not the ask() context
    domain = _tighten_domain_by_assumption(domain, lifted.params, assumption)
    try:
        subs, bound_context, assumed_params, pins = _domain_assumptions(lifted.params, domain)
    except InvalidDomain as e:
        return ProofResult("unliftable", sketch=f"declared domain is not "
                           f"projectable: {e}")

    def _subs_one_maybe_array(e, subs):
        if isinstance(e, _SymbolicArray):
            return _SymbolicArray(e.expr.subs(subs, simultaneous=True), e.index,
                                  e.length.subs(subs, simultaneous=True))
        return e.subs(subs, simultaneous=True)

    def _subs_maybe_tuple(expr, subs):
        if not subs:
            return expr
        return (tuple(_subs_one_maybe_array(e, subs) for e in expr) if isinstance(expr, tuple)
               else _subs_one_maybe_array(expr, subs))

    def _nonidentity_call_args(src: str) -> bool:
        # does the law call f itself with anything other than each
        # parameter in its own position? `f(-partial, sigma)` or
        # `f(y, x)` substitutes a
        # transformed argument into f's PRE-BAKED body, whose sign
        # resolution belonged to the original argument, the false-
        # disproof hazard. Two argument shapes cannot trigger it: a
        # numeric LITERAL inside the parameter's own declared domain
        # (it satisfies every assumption the bake derives from that
        # domain), and any argument to a funcs= BOUND function (a
        # bound function's body is lifted with plain symbols, so the
        # composite argument substitutes in carrying its own true
        # assumptions; there is no pre-collapsed sign to contradict).
        from ..domain import domain_contains
        param_order = list(lifted.params)
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "f":
                for i, a in enumerate(node.args):
                    if i >= len(param_order):
                        return True
                    if isinstance(a, ast.Name) and a.id in lifted.params:
                        if a.id == param_order[i]:
                            continue
                        # another parameter in this position: its own
                        # domain, not this position's, holds here
                        return True
                    try:
                        value = ast.literal_eval(a)
                    except (ValueError, SyntaxError):
                        return True
                    if not isinstance(value, (int, float)) \
                            or isinstance(value, bool):
                        return True
                    bound = domain.get(param_order[i])
                    if bound is None:
                        # no bound means no assumption is baked for
                        # this parameter, nothing to contradict
                        continue
                    try:
                        if not domain_contains(float(value), bound):
                            return True
                    except Exception:
                        return True
        return False

    keep_plain = lifted.branch_complete or (
        _nonidentity_call_args(lhs_src)
        or (bool(rhs_src) and _nonidentity_call_args(rhs_src)))
    if keep_plain and subs:
        # a piecewise lift keeps its plain symbols: baking a sign
        # assumption in would collapse the branches the declared domain
        # doesn't select, which is only sound for bare-parameter calls.
        # The same applies whenever the law passes f anything but each
        # parameter in its own position: sympy simplifies the body
        # under the baked assumptions (Abs(positive_sym) becomes the
        # symbol, sqrt(x**2) becomes x), so a later f(-partial, ...) or
        # f(y, x) substitution lands in a body whose simplification
        # belonged to the ORIGINAL argument's domain. The domain
        # still acts, through bound_context and pins, both remapped
        # back onto the original symbols here.
        inverse = {new_sym: old_sym for old_sym, new_sym in subs.items()}
        if bound_context is not None:
            bound_context = bound_context.subs(inverse)
        pins = {inverse.get(sym, sym): value for sym, value in pins.items()}
        subs, assumed_params = {}, lifted.params
    lifted = replace(lifted, expr=_subs_maybe_tuple(lifted.expr, subs),
                     params=assumed_params)
    if subs and piecewise_guards:
        # raise guards were collected over the plain parameter symbols;
        # the assumption bake just renamed those in the lift, and the
        # guard machinery below matches symbols by object, remap, or
        # every guard silently stops resolving against the domain
        piecewise_guards = [(cond.subs(subs, simultaneous=True), exc)
                            for cond, exc in piecewise_guards]

    def build(src: str, aux: dict):
        # lowering under the tier's own budget: an extensive attempt
        # gives the limit/antiderivative evaluation the extensive cap,
        # not just the strategy ladder (a hard asymptotic limit that
        # outruns the fast cap gets its real chance before the claim
        # reports unliftable)
        from .._timeout import (EXTENSIVE_TIMEOUT_SECONDS,
                                FAST_TIMEOUT_SECONDS, tier_budget)
        cap = EXTENSIVE_TIMEOUT_SECONDS if extensive else FAST_TIMEOUT_SECONDS
        try:
            tree = ast.parse(src, mode="eval")
            with tier_budget(cap):
                return _law_to_sympy(tree, lifted, set(lifted.params), aux)
        except (SyntaxError, NotSymbolic) as e:
            raise NotSymbolic(str(e)) from e

    from ..conjecture import DEFAULT_TOLERANCE
    aux: dict = {}
    from .._tolerance import bare
    eps_val = sympy.Float(bare(tolerance, "ε in a proof")
                          if tolerance is not None else DEFAULT_TOLERANCE)
    aux["eps"] = aux["epsilon"] = aux["ε"] = eps_val
    if aux_funcs_lifted:
        aux[_AUX_FUNCS_KEY] = aux_funcs_lifted
    # ONE variable pipeline: a `let`-declared free variable with a
    # declared bound gets exactly the treatment a real parameter gets,
    # an assumption-carrying symbol (so sign facts reach every
    # simplification) and, below, membership in the params handed to
    # the deciders (so the interval machinery bounds it). Without this,
    # `let wa be [0,20]` proved strictly less than `for wa in [0,20]`
    # over the identical mathematics.
    from ..domain import bound_assumptions as _bound_assumptions
    from ..domain import bound_context as _bound_ctx
    let_symbols: dict = {}
    for let_name, let_bound in domain.items():
        if let_name in lifted.params or let_name in aux:
            continue
        try:
            kwargs = _bound_assumptions(let_bound)
        except Exception:
            kwargs = None
        sym = sympy.Symbol(let_name, **(kwargs or {"real": True}))
        aux[let_name] = sym
        let_symbols[let_name] = sym
        try:
            pred = _bound_ctx(sym, let_bound)
        except Exception:
            pred = None
        if pred is not None:
            bound_context = pred if bound_context is None \
                else sympy.And(bound_context, pred)
    try:
        lhs = build(lhs_src, aux)
        rhs = build(rhs_src, aux)
    except NotSymbolic as e:
        return ProofResult("unliftable", sketch=f"claim statement not derivable: {e}")
    if let_symbols:
        # the deciders' interval/hull machinery works off `params`;
        # bound let-variables join it so their declared ranges bound
        # them exactly like parameter domains do
        lifted = replace(lifted, params={**lifted.params, **let_symbols})
    assumed_gaps: list = []
    assumed_nonzero: list = []
    for a_lhs_src, a_rel, a_rhs_src in (assumption or []):
        # normalize each `A <rel> B` conjunct to a nonnegative gap:
        # gap >= 0 (or > 0 when strict), usable both as an ask()
        # predicate and for excluding raise guards the assumed region
        # provably avoids
        try:
            a_lhs, a_rhs = build(a_lhs_src, aux), build(a_rhs_src, aux)
        except NotSymbolic as e:
            return ProofResult("unliftable",
                               sketch=f"assuming clause not derivable: {e}")
        if a_rel == "==":
            gap = a_lhs - a_rhs
            assumed_gaps.append((gap, False))
            assumed_gaps.append((-gap, False))
            pred = sympy.Q.zero(gap)
        elif a_rel == "!=":
            gap = a_lhs - a_rhs
            assumed_nonzero.append(gap)
            pred = sympy.Q.nonzero(gap)
        else:
            gap = (a_lhs - a_rhs) if a_rel in (">=", ">") else (a_rhs - a_lhs)
            strict = a_rel in (">", "<")
            assumed_gaps.append((gap, strict))
            pred = sympy.Q.positive(gap) if strict else sympy.Q.nonnegative(gap)
        bound_context = pred if bound_context is None \
            else sympy.And(bound_context, pred)

    # degenerate-domain pins apply HERE, after the law is converted,
    # never baked into the lifted expression first, which would collapse
    # it to a constant before f(q, p)-style argument order can mean
    # anything (see _domain_assumptions' own docstring: a pre-baked pin
    # once made f(q, p) == f(p, q) falsely "prove" under two pins).
    if pins:
        def _pin(e):
            if isinstance(e, tuple):
                return tuple(_pin(v) for v in e)
            if isinstance(e, _SymbolicArray):
                return _SymbolicArray(e.expr.subs(pins, simultaneous=True), e.index,
                                      e.length.subs(pins, simultaneous=True))
            return e.subs(pins, simultaneous=True)
        lhs, rhs = _pin(lhs), _pin(rhs)
    text_pins = _opaque_pins(lifted, domain)
    if text_pins:
        # a parameter fixed to one string (a finite-set split's piece)
        # is substituted by the symbol the lift gave that string, and
        # the branch conditions that compare it are decided
        def _pin_text(e):
            if isinstance(e, tuple):
                return tuple(_pin_text(v) for v in e)
            if isinstance(e, _SymbolicArray):
                return _SymbolicArray(e.expr.subs(text_pins, simultaneous=True), e.index,
                                      e.length.subs(text_pins, simultaneous=True))
            return e.subs(text_pins, simultaneous=True)
        lhs = _decide_opaque_relations(_pin_text(lhs), lifted.opaque)
        rhs = _decide_opaque_relations(_pin_text(rhs), lifted.opaque)

    if relation in ("==", "~=", "!=", "<", "<=", ">", ">="):
        from ..domain import bound_assumptions as _assumptions_of
        integer_names = {p for p, k in (facts.param_kinds or {}).items()
                         if k == "int"}
        for name, bound in domain.items():
            try:
                if (_assumptions_of(bound) or {}).get("integer"):
                    integer_names.add(name)
            except Exception:
                continue
        side_gate = _claim_side_value_gate(
            [lhs_src, rhs_src], build, aux, domain, bound_context,
            lifted.params, extensive, integer_names)
        if side_gate is not None and side_gate.status == "disproven":
            return side_gate
        if side_gate is not None and _walk_notes is not None:
            _walk_notes.setdefault("claim_side", side_gate.sketch)

    if isinstance(lhs, _SymbolicArray) or isinstance(rhs, _SymbolicArray):
        return ProofResult("unliftable", sketch="an array-valued expression must "
                           "be indexed, e.g. f(...)[i], before it can be compared")

    lhs_tuple, rhs_tuple = isinstance(lhs, tuple), isinstance(rhs, tuple)
    if lhs_tuple != rhs_tuple:
        return ProofResult("unliftable", sketch="cannot compare a tuple-valued "
                           "expression (a function that returns more than one "
                           "value) against a single scalar expression")
    if lhs_tuple and len(lhs) != len(rhs):
        return ProofResult("unliftable", sketch=f"tuple length mismatch: "
                           f"{len(lhs)}-tuple vs {len(rhs)}-tuple")

    def _mechanized(result: ProofResult) -> ProofResult:
        if route_mechanism and result.status in ("proven", "disproven"):
            return replace(result, meta={**result.meta,
                                         "mathema.derive_route": route_mechanism})
        return result

    def _quantified(result: ProofResult) -> ProofResult:
        result = _mechanized(result)
        if result.status != "proven":
            return result
        kink = _kink_in_domain(aux.get(_KINKS_KEY) or [], domain)
        if kink is not None:
            return ProofResult(
                "undecided",
                sketch=f"{result.sketch}; not kept as a proof: a derivative "
                       f"in the claim does not exist where {kink}, which the "
                       f"declared domain does not exclude",
                meta=dict(result.meta))
        names = (_free_names(lhs) | _free_names(rhs)) if not lhs_tuple else \
            set().union(*(_free_names(lv) | _free_names(rv) for lv, rv in zip(lhs, rhs)))
        return replace(result, quantifier=_quantifier_clause(
            names, list(lifted.params), domain))

    own_guards = piecewise_guards[:own_count]
    if (piecewise_guards and assume_defined) \
            or (own_guards and exclude_own_guards):
        # `assuming defined(f)` quantifies over exactly the region
        # where every call returns: the raise regions are excluded by
        # the quantifier itself, and their negations feed the decision
        # machinery as algebraic assumptions
        triples = _call_guard_conditions(lhs_src, rhs_src, lifted,
                                         piecewise_guards if assume_defined
                                         else own_guards,
                                         bound_funcs=aux_funcs_lifted)
        if triples:
            d_gaps, d_nonzero, d_preds = _defined_assumptions(
                [t[0] for t in triples])
            assumed_gaps.extend(d_gaps)
            assumed_nonzero.extend(d_nonzero)
            for pred in d_preds:
                bound_context = pred if bound_context is None \
                    else sympy.And(bound_context, pred)
    # `exclude_own_guards`: a claim binding no domain is read over the
    # working domain, where f's own raise branches refuse their inputs
    verdict_guards = ([] if assume_defined else
                      piecewise_guards[own_count:] if exclude_own_guards
                      else piecewise_guards)
    if verdict_guards or aux_funcs_guards:
        from .._timeout import (EXTENSIVE_TIMEOUT_SECONDS,
                                FAST_TIMEOUT_SECONDS, _with_timeout)
        guard_clock = EXTENSIVE_TIMEOUT_SECONDS if extensive \
            else FAST_TIMEOUT_SECONDS
        try:
            raise_verdict = _with_timeout(
                lambda: _raise_region_verdict(
                    lhs_src, rhs_src, lifted, verdict_guards, domain,
                    bound_funcs=aux_funcs_lifted,
                    assumed_gaps=assumed_gaps,
                    assumed_nonzero=assumed_nonzero,
                    aux_guards=aux_funcs_guards,
                    callables={"f": fn, **(funcs or {})}),
                guard_clock)
        except TimeoutError:
            # ran out of clock neither witnessing nor excluding: the
            # same honest resting place as an undecidable guard
            raise_verdict = ProofResult(
                "undecided",
                sketch="raise-region analysis exceeded its wall clock, "
                       "narrow the domain to where every call returns, or "
                       "state the raising region as its own raises(...) "
                       "claim", meta={"mathema.timeout": "fast"})
        if raise_verdict is not None:
            if raise_verdict.status == "undecided" and piecewise_hint:
                raise_verdict = replace(raise_verdict,
                                        sketch=f"{raise_verdict.sketch}; "
                                               f"{piecewise_hint}")
            return _mechanized(raise_verdict)
    if not lhs_tuple:
        from .._timeout import (EXTENSIVE_TIMEOUT_SECONDS as _EXT,
                                FAST_TIMEOUT_SECONDS as _FAST,
                                _with_timeout as _capped)
        try:
            side_verdict = _capped(
                lambda: _claim_side_verdict(
                    lhs_src, rhs_src, lambda src: build(src, aux), domain,
                    lifted.params, assumed_gaps, assumed_nonzero,
                    {p for p, k in (facts.param_kinds or {}).items()
                     if k == "int"}),
                _EXT if extensive else _FAST)
        except TimeoutError:
            side_verdict = ProofResult(
                "undecided",
                sketch="whether the claim's own sides have a real value "
                       "over the domain exceeded its wall clock",
                meta={"mathema.timeout": "fast"})
        if side_verdict is not None:
            return _mechanized(side_verdict)
    try:
        if lhs_tuple:
            # a claim against a tuple-valued f(...) (a function returning
            # more than one value, e.g. `return x, y`) is elementwise: each
            # position gets its own _prove_relation call, combined below;
            # proven only if every element is, disproven if any is (that's
            # already a counterexample to the whole claim), else undecided.
            results = [_prove_relation(lv, rv, relation, domain, bound_context, lifted.params,
                                  opaque=lifted.opaque, extensive=extensive,
                                  tolerance=tolerance if tolerance is not None else 1e-9)
                      for lv, rv in zip(lhs, rhs)]
            sketch = "; ".join(f"[{i}] {r.sketch}" for i, r in enumerate(results) if r.sketch)
            statuses = {r.status for r in results}
            if statuses == {"proven"}:
                return _quantified(ProofResult("proven", sketch=sketch))
            if "disproven" in statuses:
                return ProofResult("disproven", sketch=sketch)
            return ProofResult("undecided", sketch=sketch)
        result = _prove_relation(lhs, rhs, relation, domain, bound_context, lifted.params,
                                 opaque=lifted.opaque,
                                 tolerance=tolerance if tolerance is not None else 1e-9)
        if result.status == "undecided" and _split_depth == 0:
            # the fast-pass rescue rungs: squaring for radical
            # comparisons, loggamma canonicalization, and the
            # nonnegative-gap WLOG substitution. Each is gated by a
            # near-free structural precheck and capped at the fast wall
            # clock (see _extensive.fast_rescue_attempts). Not behind
            # extensive; cheap on exactly the claims that can use
            # them, free on the rest.
            from ._strategies import fast_rescue_attempts
            rescue = fast_rescue_attempts(lhs, rhs, relation, domain,
                                          lifted.params)
            if rescue is not None:
                result = rescue
        if result.status == "undecided" and extensive:
            # the strategy ladder, not just a longer leash: root
            # isolation, interval refinement, the rewrite gallery, the
            # substitution library, then one widened-cap retry of the
            # base procedure (see _extensive).
            from ._extensive import extensive_ladder
            from ._smt import available as _smt_available
            ladder_result, attempted = extensive_ladder(
                lhs, rhs, relation, domain, bound_context, lifted.params,
                opaque=lifted.opaque)
            if ladder_result is not None:
                result = ladder_result
            elif attempted:
                result = replace(result, sketch=f"{result.sketch}; extensive "
                                 "attempts did not settle it either: "
                                 + ", ".join(attempted))
                # the ladder reached the point where the nlsat rung runs
                # with the optional extra installed
                smt_hint = ("interval refinement" in attempted
                            and not _smt_available())
        if result.status == "undecided":
            result = _try_case_split(lhs, rhs, relation, domain, bound_context, lifted.params,
                                     opaque=lifted.opaque, extensive=extensive) or result
        if (result.status == "undecided" and lifted.opaque is not None
                and any(lifted.opaque.is_opaque_symbol(s)
                        for s in lhs.free_symbols | rhs.free_symbols)):
            # a branch on a non-numeric value the domain leaves open: one
            # case per member of the parameter's finite set
            split = _try_domain_split(fn, facts, lhs_src, rhs_src, relation,
                                      domain or {}, tolerance, max_callee_depth,
                                      extensive, _split_depth, funcs=funcs,
                                      assumption=assumption,
                                      assume_defined=assume_defined,
                                      exclude_own_guards=exclude_own_guards)
            if split is not None:
                result = split
        if result.status == "undecided" and piecewise_hint:
            # the branch-pruning diagnosis stays actionable even though
            # the piecewise lift got further than pruning did
            result = replace(result, sketch=f"{result.sketch}; {piecewise_hint}")
        if result.status == "undecided":
            # hand the resolved symbolic sides to the caller: the
            # numeric fallback can lambdify and sample the exact
            # intermediate the proof stalled on (a d()/integrate() law
            # the probe route cannot evaluate lives on through it)
            result = replace(result, intermediates=(lhs, rhs,
                                                    dict(lifted.params),
                                                    lifted.opaque))
        if aux.get(_LIM_NOTE_KEY):
            # terse input, explicit output: the direction the engine
            # resolved for an undirected finite-point limit is stated
            # in the record, never silently applied
            note = aux.pop(_LIM_NOTE_KEY)
            result = replace(result, sketch=f"{result.sketch}; {note}"
                             if result.sketch else note)
        if result.status == "undecided" and smt_hint:
            result = replace(result, sketch=f"{result.sketch}; {SMT_HINT}")
        return _quantified(result)
    except TimeoutError:
        result = ProofResult("undecided",
                             sketch="proof attempt exceeded its wall clock",
                             meta={"mathema.timeout": "fast"})
        try:
            if not isinstance(lhs, tuple) and not isinstance(rhs, tuple):
                result = replace(result,
                                 intermediates=(lhs, rhs, dict(lifted.params),
                                                lifted.opaque))
        except NameError:
            pass   # the clock expired before the sides were even built
        return result
    except Exception as e:
        return ProofResult("undecided", sketch=f"{type(e).__name__} during proof: {e}")


def suspended_call_refusal(fn) -> "str | None":
    """Intent:
        Why derive reads nothing of `fn`: it is a wrapper whose call is
        not read (`wrapper_refusal`), or calling it returns a generator
        or coroutine object in place of running its body
        (`call_suspends`). None when the call runs the body derive
        reads.
    """
    from ._base import call_suspends, innermost, wrapper_refusal
    wrapped = wrapper_refusal(fn)
    if wrapped is not None:
        return wrapped
    kind = call_suspends(innermost(fn))
    if kind is None:
        return None
    # :draft
    return (f"calling the function returns {kind} object, which runs none of the "
            f"body until it is iterated or awaited, so the body is not what the "
            f"call does")


def _unread_parameters(fn, facts, domain: "dict | None" = None,
                       structures_admit: bool = False,
                       missing: "dict | None" = None) -> frozenset:  # :draft
    """Intent:
        The parameters no value passed for changes what the call does: the
        function's body never names them, or names one only as the target
        of a single `del` statement of its own top level, which runs at
        most once and reads nothing; and nothing between the call and the
        body reads them (`parameters_no_wrapper_reads`). A body that names
        `locals`, `vars`, `eval` or `exec`, which can read its parameters
        without naming them, has none. With `domain`, a parameter a domain
        guard judges and lets through at every member of its finite set
        counts too: no value of that set changes what the call does, a
        missing value it lists realised by the parameter's resolution in
        `missing`.
    """
    from ._base import parameters_no_wrapper_reads
    tree = getattr(facts, "tree", None)
    if tree is None or not hasattr(tree, "body"):
        return frozenset()
    names = [n for stmt in tree.body for n in ast.walk(stmt) if isinstance(n, ast.Name)]
    named = {n.id for n in names}
    if named & {"locals", "vars", "eval", "exec"}:
        return frozenset()
    deleted = [target for stmt in tree.body if isinstance(stmt, ast.Delete)
               for target in stmt.targets if isinstance(target, ast.Name)]
    only_deleted = {t.id for t in deleted
                    if sum(1 for n in names if n.id == t.id) == 1}
    unnamed = frozenset(p for p in facts.params if p not in named or p in only_deleted)
    return unnamed and parameters_no_wrapper_reads(fn, unnamed, domain, structures_admit,
                                                   missing)


def _listed_missing(domain: dict) -> list:
    """Intent:
        `x = nan` for each missing value a parameter's finite set lists
        (a sentinel member, or the absence the set admits), in parameter
        order; empty when no finite set lists one. A missing value a
        type clause admits beside an interval (`[-5, -1] : float|nan`)
        is the type's, governed by the missing-value policies, and is
        not listed.
    """
    from ..domain import ABSENT, Domain, _as_domain, _is_enumerated, _set_sentinels
    out = []
    for param, bound in domain.items():
        try:
            dom = _as_domain(bound)
        except Exception:
            continue
        if not _is_enumerated(dom):
            continue
        found = [str(s) for s in _set_sentinels(dom)]
        if isinstance(dom, Domain) and dom.absent and ABSENT not in _set_sentinels(dom):
            found.append(str(ABSENT))
        out += [f"{param} = {s}" for s in found]
    return out


def try_prove_raises(fn, facts, call_src: str, exc_name: str | None,
                     domain: dict | None = None, max_callee_depth: int = 3,
                     bound_names: frozenset = frozenset(),
                     missing: "dict | None" = None) -> ProofResult:
    """A raises(...) claim on the derive route, only ever reachable via
    domain-conditioned branch pruning: a raises claim with no declared
    domain specific enough to determine which branch runs stays
    unliftable, the same as any other derive claim would with an
    unresolvable branch. `call_src` must be a bare `f(...)` call; the
    reading binds the domain to the function's own parameters, so a proof
    stands only when the call passes each parameter the value the domain
    gives it (`_call_departs_from_domain`). `bound_names` are the names
    the claim binds besides its domain's (a function letter), none of
    which reads as a constant of the claim language. `missing` maps a
    parameter to the resolution of the missing values its set lists, the
    values the claim's points give it. `max_callee_depth` is
    forwarded to lift_conditioned(), see lift()'s own docstring."""
    from ._base import call_keywords, hashes_its_arguments, parameters_no_wrapper_reads
    try:
        tree = ast.parse(call_src, mode="eval")
    except SyntaxError as e:
        return ProofResult("unliftable", sketch=f"unparseable call: {e}")
    if not (isinstance(tree.body, ast.Call) and isinstance(tree.body.func, ast.Name)
            and tree.body.func.id == "f"):
        return ProofResult("unliftable", sketch="raises(...) needs a bare f(...) call")
    from ._conditioned import call_constants
    params = _call_parameters(fn, facts.params)
    reading = _CallReading(
        params=params, domain=domain or {},
        taken=frozenset(facts.params) | frozenset(domain or {}) | frozenset(bound_names))
    with call_keywords(call_src), call_constants(_scalar_constants(tree.body, reading)):
        proof = _raises_read(fn, facts, exc_name, domain, max_callee_depth, missing)
        if proof.status != "proven":
            return proof
        refused = _structure_guard_refusal(fn, tree.body, reading)  # :draft
        if refused is not None:
            return ProofResult("unliftable", sketch=refused)
        untouched = parameters_no_wrapper_reads(fn, params, structures_admit=True)
        reading = replace(
            reading, untouched=untouched,
            unread=_unread_parameters(fn, facts, structures_admit=True) & untouched,
            hashed=hashes_its_arguments(fn))
    if _call_departs_from_domain(tree.body, reading):  # :draft
        return ProofResult("unliftable", sketch=(
            # :draft
            f"derive reads raises(...) at f({', '.join(params)}) over the "
            f"claim's domain, and the call written is {call_src}"))
    unread = _unread_argument(tree.body, reading)
    if unread is not None and unread[1] is not None:
        return ProofResult("unliftable", sketch=(
            # :draft
            f"the argument `{unread[0]}` is not read: {unread[1]} is a form derive "
            f"does not read in a call's argument"))
    if unread is not None:
        return ProofResult("unliftable", sketch=(
            # :draft
            f"the call's argument `{unread[0]}` is evaluated before the function runs, "
            f"and is not read as unable to raise"))
    return proof


def _structure_guard_refusal(fn, call: ast.Call, reading: "_CallReading") -> "str | None":  # :draft
    """Intent:
        Why an `enforce_structure` guard around the function is not read
        to let the call through, None when there is no such guard or each
        lets every value through. For each parameter a guard declares a
        structure on, the value the call passes is judged as the guard
        judges it, by the property's own check: a constant in that place
        (`_constant_value`) at its value; the parameter's own variable at
        every member of the finite set the domain binds it to, or, for an
        interval, only when the properties are `is_finite` and `is_real`
        and the interval has no infinite closed end, since every real
        number of it then has both. Anything else is not read: a parameter
        the call does not fill or the domain does not bind, another
        property over an interval, a listed missing value.
    """
    import math
    from .. import matrices
    from ..domain import Interval, _as_domain, is_sentinel
    from ._base import structure_guards
    guards = structure_guards(fn)
    if not guards:
        return None
    pairs = dict(zip(reading.params, _positional_arguments(call)))
    pairs.update({k.arg: k.value for k in call.keywords if k.arg is not None})

    def passes(prop: str, value) -> bool:
        entry = matrices.PROPERTIES.get(prop)
        if entry is None:
            return False
        found = entry.check(value)
        return not (found is False or (found is None and entry.level == "finite"
                                       and not matrices.is_numeric(value)))

    def admitted(param: str, props) -> bool:
        argument = pairs.get(param)
        if argument is None:
            return False
        value = _constant_value(argument, reading.taken)
        if value is not _UNREAD:
            return all(passes(prop, value) for prop in props)
        if not (isinstance(argument, ast.Name) and argument.id == param
                and param in reading.domain):
            return False
        dom = _as_domain(reading.domain[param])
        if dom.dims or dom.base_type not in ("R", "Z", "N") or not dom.pieces:
            return False
        for piece in dom.pieces:
            if isinstance(piece, frozenset):
                if any(is_sentinel(v) or not all(passes(prop, v) for prop in props)
                       for v in piece):
                    return False
            elif isinstance(piece, Interval) or (isinstance(piece, tuple) and len(piece) == 2):
                closed = (getattr(piece, "closed_lo", True), getattr(piece, "closed_hi", True))
                if not set(props) <= {"is_finite", "is_real"} or any(
                        not _is_number(end) or end != end
                        or (math.isinf(end) and shut) for end, shut in zip(piece, closed)):
                    return False
            else:
                return False
        return True

    try:
        for declared in guards:
            if declared is None:
                return "an enforce_structure guard around the function is not read"
            for param, props in declared.items():
                if not admitted(param, props):
                    return (f"the enforce_structure guard judges `{param}` "
                            f"({', '.join(sorted(props))}) before the function runs, and is "
                            f"not read to let through every value the call passes for it")
    except Exception as error:
        return f"an enforce_structure guard around the function is not read ({type(error).__name__})"
    return None


def _scalar_constants(call: ast.Call, reading: "_CallReading") -> dict:  # :draft
    """Intent:
        `{parameter: value}` for each parameter the domain does not bind
        whose place in the call holds a constant (`_constant_value`) that
        is an `int`, a `float`, a `bool`, a `str`, a tuple, a list or None: the value the
        function's body runs with there. Empty for a call that fills a
        parameter twice or one the function does not have.
    """
    pairs = [(reading.params[i] if i < len(reading.params) else None, a)
             for i, a in enumerate(_positional_arguments(call))]
    pairs += [(k.arg if k.arg in reading.params else None, k.value) for k in call.keywords]
    names = [param for param, _ in pairs]
    if None in names or len(set(names)) != len(names):
        return {}
    out = {}
    for param, argument in pairs:
        value = _constant_value(argument, reading.taken)
        if param not in reading.domain and value is not _UNREAD \
                and (value is None or type(value) in (int, float, bool, str, tuple, list)):
            out[param] = value
    return out


def _call_parameters(fn, params: list) -> list:  # :draft
    """Intent:
        The parameters a call of `fn` fills, in order: `params` without
        its first when `fn` is a method bound to an instance of a plain
        Python function whose first parameter that is, since the call
        `f(a, b)` runs the function at `(instance, a, b)`; `params`
        itself for anything else.
    """
    import types
    held = getattr(fn, "__func__", None)
    if type(fn) is types.MethodType and type(held) is types.FunctionType \
            and "__wrapped__" not in vars(held) and params \
            and held.__code__.co_argcount >= 1 \
            and held.__code__.co_varnames[0] == params[0]:
        return list(params[1:])
    return list(params)


@dataclass(frozen=True)
class _CallReading:
    """Intent:
        What reading the arguments of a claim's call needs to know of the
        function and the claim: `params`, the parameters the call fills in
        order; `domain`, the sets the claim binds; `taken`, every name
        that stands for a variable or a bound function in the claim, so is
        not a constant of the claim language; `untouched`, the parameters
        no wrapper on the way reads (`parameters_no_wrapper_reads`);
        `unread`, the ones among them the body never reads either
        (`_unread_parameters`); and `hashed`, whether a wrapper on the way
        hashes each argument (`hashes_its_arguments`).
    """
    params: list
    domain: dict
    taken: frozenset = frozenset()
    untouched: frozenset = frozenset()
    unread: frozenset = frozenset()
    hashed: bool = False


_UNREAD = object()


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _constant_value(node: ast.AST, taken: frozenset = frozenset()):  # :draft
    """Intent:
        The value an expression of the claim language evaluates to when it
        names no variable and no step of evaluating it can raise; `_UNREAD`
        for anything else. Read:

        - a literal;
        - a constant of the claim language (`pi`, `e`, `inf`, `nan`), unless
          the claim binds that name (`taken`), in which case it is a
          variable;
        - `+a` and `-a` of a truth value, an integer;
        - over integers and floats: `+a`, `-a`, `a + b`, `a - b`, `a * b`,
          and `a / b`, `a // b`, `a % b` with `b` not zero, each computed
          here, so an overflow is seen and leaves it unread;
        - a comparison of integers and floats with `<`, `<=`, `>`, `>=`,
          `==`, `!=`, and an identity or membership test as
          `_constant_test` reads it;
        - a call of the claim language that gives a value (`_constant_call`):
          `abs(a)`, `sqrt(a)`, `max(a, b)`, `len`, `sum`, `sorted`, `str`;
        - a power of numbers, computed here; an integer power is read only
          while its result stays within `_POWER_BITS` bits;
        - `not a`; `a and b`, `a or b` and `b if a else c`, the operands
          Python evaluates each read this way and no other (`1 or 1 / 0` is
          1, `0 or 1 / 0` is unread);
        - a tuple, a list or a string subscripted by an integer or a truth
          value, where the index is in range;
        - a dict display of plain keys subscripted by a key it holds
          (`_dict_display`);
        - a string, a tuple or a list times an integer (`_constant_repeat`);
        - a tuple or a list of expressions each read this way.

        Anything else is not read (`_unread_form` names the form).
    """
    from .._math_vocab import MATH_CONSTANTS
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in taken or node.id not in MATH_CONSTANTS:
            return _UNREAD
        return MATH_CONSTANTS[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_constant_value(item, taken) for item in node.elts]
        if any(item is _UNREAD for item in items):
            return _UNREAD
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _constant_value(node.operand, taken)
        if not (_is_number(value) or type(value) is bool):  # :draft
            return _UNREAD
        return -value if isinstance(node.op, ast.USub) else +value
    if isinstance(node, ast.Compare):
        values = [_constant_value(side, taken) for side in [node.left, *node.comparators]]
        if any(value is _UNREAD for value in values):
            return _UNREAD
        results = [_constant_test(op, a, b)
                   for op, a, b in zip(node.ops, values, values[1:])]
        if any(result is _UNREAD for result in results):
            return _UNREAD
        return all(results)
    if isinstance(node, ast.Call):
        return _constant_call(node, taken)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _constant_value(node.operand, taken)
        return _UNREAD if value is _UNREAD else not value
    if isinstance(node, ast.BoolOp):
        # operands in order, as Python runs them: the first that settles
        # the result ends it, and none after it is evaluated  :draft
        stops = (lambda v: not v) if isinstance(node.op, ast.And) else bool
        value = _UNREAD
        for operand in node.values:
            value = _constant_value(operand, taken)
            if value is _UNREAD or stops(value):
                break
        return value
    if isinstance(node, ast.IfExp):
        # the test, then the one branch it selects  :draft
        test = _constant_value(node.test, taken)
        if test is _UNREAD:
            return _UNREAD
        return _constant_value(node.body if test else node.orelse, taken)
    if isinstance(node, ast.Subscript):
        index = _constant_value(node.slice, taken)
        if isinstance(node.value, ast.Dict):  # :draft
            pairs = _dict_display(node.value, taken)
            if pairs is _UNREAD or not _is_plain_key(index) or index not in pairs:
                return _UNREAD
            return pairs[index]
        held = _constant_value(node.value, taken)
        if type(held) not in (tuple, list, str) or type(index) not in (int, bool) \
                or not -len(held) <= index < len(held):
            return _UNREAD
        return held[index]
    if not isinstance(node, ast.BinOp):
        return _UNREAD
    a, b = _constant_value(node.left, taken), _constant_value(node.right, taken)
    if isinstance(node.op, ast.Mult):  # :draft
        repeated = _constant_repeat(a, b)
        if repeated is not _UNREAD:
            return repeated
    if not (_is_number(a) and _is_number(b)):
        return _UNREAD
    if isinstance(node.op, ast.Pow):
        return _constant_power(a, b)
    try:
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if b == 0:
            return _UNREAD
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.FloorDiv):
            return a // b
        if isinstance(node.op, ast.Mod):
            return a % b
    except (OverflowError, ZeroDivisionError):
        return _UNREAD
    return _UNREAD


_ORDER_TESTS = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
                ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}

#: the values Python holds one object of, so `is` on them is decided
_SINGLETONS = (None, True, False)


def _constant_test(op: ast.cmpop, a, b):  # :draft
    """Intent:
        `a <op> b` for two constants (`_constant_value`), `_UNREAD` where
        it is not read: an ordering or equality of integers and floats;
        `is` and `is not` where one side is None, True or False, the
        objects Python holds one of, so identity is equality of object;
        `in` and `not in` of any constant in a tuple or a list, which
        compares with the builtin `==` and cannot raise, and of a string
        in a string. A nan on either side of a membership test is not
        read, since the test then turns on object identity.
    """
    if type(op) in _ORDER_TESTS:
        return _ORDER_TESTS[type(op)](a, b) if _is_number(a) and _is_number(b) else _UNREAD
    if isinstance(op, (ast.Is, ast.IsNot)):
        if not any(side is single for side in (a, b) for single in _SINGLETONS):
            return _UNREAD
        return (a is b) if isinstance(op, ast.Is) else (a is not b)
    if isinstance(op, (ast.In, ast.NotIn)):
        if type(b) is str and type(a) is str:
            found = a in b
        elif type(b) in (tuple, list) and not _holds_nan(a) and not _holds_nan(b):
            found = a in b
        else:
            return _UNREAD
        return found if isinstance(op, ast.In) else not found
    return _UNREAD


def _holds_nan(value) -> bool:
    """Intent:
        Whether a constant is a float nan or a tuple or a list holding one.
    """
    if type(value) in (tuple, list):
        return any(_holds_nan(item) for item in value)
    return type(value) is float and value != value


def _is_plain_key(value) -> bool:  # :draft
    """Intent:
        Whether a constant is an `int`, a `float` that is a number, a
        `bool` or a `str`: a key whose hash and equality are the builtin
        ones.
    """
    return type(value) in (int, bool, str) or (type(value) is float and value == value)


def _dict_display(node: ast.Dict, taken: frozenset):  # :draft
    """Intent:
        The dict a display `{k: v, ...}` builds, where every key is a
        plain constant (`_is_plain_key`) and every value a constant
        (`_constant_value`), so building it cannot raise; `_UNREAD` for a
        display that unpacks a mapping or holds anything else. Keys that
        are equal share an entry and the last value stays, as Python
        builds it.
    """
    out: dict = {}
    for key_node, value_node in zip(node.keys, node.values):
        if key_node is None:
            return _UNREAD
        key, value = _constant_value(key_node, taken), _constant_value(value_node, taken)
        if value is _UNREAD or not _is_plain_key(key):
            return _UNREAD
        out[key] = value
    return out


#: the most items a string, tuple or list repeated as a constant may have
_REPEAT_ITEMS = 4096


def _constant_repeat(a, b):  # :draft
    """Intent:
        `a * b` where one side is a string, a tuple or a list and the
        other an `int` or a `bool`: the sequence repeated, empty for a
        count of zero or less. Read only while the count is at most
        `_REPEAT_ITEMS` in magnitude and the sequence's length times that
        magnitude is at most `_REPEAT_ITEMS`; `_UNREAD` for anything else
        (`'a' * 1.5` raises TypeError, and a count past the index size,
        `'a' * -2 ** 64`, raises OverflowError).
    """
    if type(a) in (int, bool) and type(b) in (str, tuple, list):
        a, b = b, a
    if not _is_repetition(a, b) or abs(int(b)) > _REPEAT_ITEMS \
            or len(a) * abs(int(b)) > _REPEAT_ITEMS:
        return _UNREAD
    return a * b


def _is_repetition(a, b) -> bool:  # :draft
    """Intent:
        Whether `a * b` repeats a sequence: `a` a string, a tuple or a
        list and `b` an `int` or a `bool`.
    """
    return type(a) in (str, tuple, list) and type(b) in (int, bool)


#: the most bits an integer power read as a constant may have
_POWER_BITS = 4096


def _constant_power(a, b):  # :draft
    """Intent:
        `a ** b` for integers and floats, `_UNREAD` where Python raises
        (`0 ** -1`, `2.0 ** 10000`) or gives a complex number (`(-8) **
        0.5`). An integer to a non-negative integer power cannot raise; it
        is computed only while `b` times the bits of `a` stays within
        `_POWER_BITS`, and is unread above that.
    """
    if type(a) is int and type(b) is int and b >= 0 \
            and b * max(1, a.bit_length()) > _POWER_BITS:
        return _UNREAD
    try:
        result = a ** b
    except (OverflowError, ZeroDivisionError):
        return _UNREAD
    return result if _is_number(result) else _UNREAD


#: the functions of the claim language that take one number and give one
_ONE_NUMBER_FUNCTIONS = ("abs", "Abs", "sqrt", "exp", "log", "log10", "log2",
                         "sin", "cos", "tan", "floor", "ceil")


def _constant_call(node: ast.Call, taken: frozenset):  # :draft
    """Intent:
        The value of a call of the claim language over constants
        (`_constant_value`), run through the claim language's own table:
        `abs`, `sqrt`, `exp`, the logarithms, `sin`, `cos`, `tan`, `floor`
        or `ceil` of one integer or float, `min` or `max` of two or more,
        kept when the result is an integer or a float; `len` of a tuple, a
        list or a string, which the claim language spells `dim(v, 0)` and
        runs through its own `dim`; `sum` and `sorted` of a tuple or a list of
        integers and floats; `str` of a number, a string, None or a truth
        value, where the table gives that name Python's own builtin. A
        call that raises here (`exp(1000)`, `log(0)`, `sqrt(-1)`, `str` of
        an integer too long to print) is unread, and so is a name the
        claim binds and any other call.
    """
    from ..conjecture import _SAFE_FUNCS
    if not isinstance(node.func, ast.Name) or node.keywords or node.func.id in taken:
        return _UNREAD
    name = node.func.id
    called = _SAFE_FUNCS.get(name)
    values = [_constant_value(argument, taken) for argument in node.args]
    if not values or any(value is _UNREAD for value in values):
        return _UNREAD
    numbers = all(_is_number(value) for value in values)
    first = values[0]
    try:
        if numbers and name in _ONE_NUMBER_FUNCTIONS and len(values) == 1:
            result = called(first)
        elif numbers and name in ("min", "max", "Min", "Max") and len(values) >= 2:
            result = called(*values)
        elif name == "dim" and len(values) == 2 and type(first) in (tuple, list, str) \
                and type(values[1]) is int and values[1] == 0:
            # `len(v)` in a claim is read as `dim(v, 0)`
            result = called(first, 0)
        elif len(values) != 1:
            return _UNREAD
        elif called is len and type(first) in (tuple, list, str):
            return len(first)
        elif (called is sum or called is sorted) and type(first) in (tuple, list) \
                and all(_is_number(item) for item in first):
            return called(first)
        elif called is str and (first is None or type(first) in (int, float, str, bool)):
            return str(first)
        else:
            return _UNREAD
    except Exception:
        return _UNREAD
    return result if _is_number(result) else _UNREAD


#: what each form of expression the constant reading has no rule for is called
_FORM_WORDS = (
    (ast.Dict, "a dict display"), (ast.Set, "a set display"),
    (ast.ListComp, "a list comprehension"), (ast.SetComp, "a set comprehension"),
    (ast.DictComp, "a dict comprehension"), (ast.GeneratorExp, "a generator expression"),
    (ast.Lambda, "a lambda"), (ast.JoinedStr, "an f-string"),
    (ast.Attribute, "an attribute"), (ast.Starred, "a starred expression"),
    (ast.Slice, "a slice"), (ast.NamedExpr, "an assignment expression"),
    (ast.Await, "an await"), (ast.Yield, "a yield"), (ast.YieldFrom, "a yield"),
)


def _unread_form(node: ast.AST, taken: frozenset = frozenset()) -> "str | None":  # :draft
    """Intent:
        Words for the form of expression that leaves `node` unread as a
        constant (`_constant_value`), where the reading has no rule for
        that form at all: "a dict display", "a call of `factorial`", "the
        operator `@`", "a subscript of a list by a slice". None when every
        form in the expression has a rule and one of them is not shown
        unable to raise at these values (`1 / 0`, `0 ** -1`, `[1][2]`).
        The innermost such form, in the order Python evaluates, is named.
    """
    if isinstance(node, ast.Lambda):
        # nothing of a lambda's body runs where it is written
        return "a lambda"
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Dict) \
            and _dict_display(node.value, taken) is not _UNREAD \
            and _constant_value(node.slice, taken) is not _UNREAD:
        # a dict display that is read, and a key it does not hold
        return None
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.expr_context, ast.operator, ast.unaryop, ast.boolop,
                              ast.cmpop, ast.keyword)):
            continue
        if isinstance(node, ast.Call) and child is node.func:
            continue
        if _constant_value(child, taken) is _UNREAD:
            return _unread_form(child, taken)
    for kind, words in _FORM_WORDS:
        if isinstance(node, kind):
            return words
    if isinstance(node, ast.Call):
        from ..conjecture import _SAFE_FUNCS
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if node.keywords:
            return "a call with a keyword"
        if name not in _ONE_NUMBER_FUNCTIONS \
                and name not in ("min", "max", "Min", "Max", "dim") \
                and not any(_SAFE_FUNCS.get(name) is known for known in (len, sum, sorted, str)):
            return f"a call of `{name}`" if name else "a call"
        values = [_constant_value(argument, taken) for argument in node.args]
        if any(_SAFE_FUNCS.get(name) is known for known in (sum, sorted, str)) and (
                len(values) != 1 or (_SAFE_FUNCS.get(name) is not str and not (
                    type(values[0]) in (tuple, list)
                    and all(_is_number(item) for item in values[0])))
                or (_SAFE_FUNCS.get(name) is str and type(values[0]) in (tuple, list))):
            # `sum` and `sorted` are read over numbers alone, `str` of
            # a scalar alone
            return (f"a call of `{name}` on a tuple or a list" if _SAFE_FUNCS.get(name) is str
                    else f"a call of `{name}` on anything but numbers")
        return None
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
        a, b = _constant_value(node.left, taken), _constant_value(node.right, taken)
        if isinstance(node.op, ast.Mult) and (_is_repetition(a, b) or _is_repetition(b, a)):
            # :draft
            return (f"a repetition of a string, a tuple or a list past {_REPEAT_ITEMS} "
                    f"items or by a count past {_REPEAT_ITEMS}")
        if not (_is_number(a) and _is_number(b)):
            return (f"the operator `{_ARITHMETIC_TEXT[type(node.op)]}` on a value that is "
                    f"not an integer or a float")
        if isinstance(node.op, ast.Pow):
            if type(a) is int and type(b) is int and b >= 0:
                return f"an integer power of more than {_POWER_BITS} bits"
            try:
                if isinstance(a ** b, complex):
                    return "a power with a complex result"
            except (OverflowError, ZeroDivisionError):
                return None
        return None
    if isinstance(node, ast.Compare) and all(
            isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))
            for op in node.ops) and not all(
            _is_number(_constant_value(side, taken)) for side in [node.left, *node.comparators]):
        return "a comparison of values that are not integers or floats"
    if isinstance(node, ast.Name):
        return f"the name `{node.id}`"
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.MatMult, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
        return f"the operator `{_OPERATOR_TEXT[type(node.op)]}`"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return "the operator `~`"
    if isinstance(node, ast.Compare) and not all(
            isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))
            for op in node.ops):
        return "a membership or identity test"
    return None


_ARITHMETIC_TEXT = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
                    ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**"}

_OPERATOR_TEXT = {ast.MatMult: "@", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
                  ast.LShift: "<<", ast.RShift: ">>"}


def _positional_arguments(call: ast.Call) -> list:  # :draft
    """Intent:
        The positional arguments of a call as Python passes them, a
        starred tuple or list display (`*[1, 2]`) replaced by its elements
        in order. Any other starred argument stays as it is written.
    """
    out: list = []
    for argument in call.args:
        if isinstance(argument, ast.Starred) and isinstance(argument.value, (ast.Tuple, ast.List)) \
                and not any(isinstance(item, ast.Starred) for item in argument.value.elts):
            out += argument.value.elts
        else:
            out.append(argument)
    return out


def _folded_number(node: ast.AST, taken: frozenset = frozenset()) -> "int | float | None":  # :draft
    """Intent:
        The integer or float a constant expression of the claim language
        evaluates to (`_constant_value`), None when it is not read or its
        value is not a number.
    """
    value = _constant_value(node, taken)
    return value if _is_number(value) else None


def _unread_argument(call: ast.Call,
                     reading: "_CallReading | None" = None) -> "tuple[str, str | None] | None":  # :draft
    """Intent:
        `(source, form)` for the first argument of the call whose
        evaluation is not read as unable to raise, None when every one is
        read: a bare name (a variable the claim binds), a constant
        expression of the claim language (`_constant_value`), or
        arithmetic on the domain's variables that cannot fail over the
        domain (`_total_over_the_domain`). `form` names
        the form of expression the reading has no rule for
        (`_unread_form`), and is None when the forms are all read and this
        one may raise. A mapping unpacked into the call (`**k`) is not
        read.
    """
    taken = reading.taken if reading is not None else frozenset()
    for keyword in call.keywords:
        if keyword.arg is None:
            return f"**{ast.unparse(keyword.value)}", "an unpacked mapping"
    for argument in [*_positional_arguments(call), *(k.value for k in call.keywords)]:
        if (isinstance(argument, ast.Name) and argument.id in taken) \
                or _constant_value(argument, taken) is not _UNREAD:
            continue
        if reading is not None and _names_a_variable(argument, reading):  # :draft
            if _total_over_the_domain(argument, reading):
                continue
            return ast.unparse(argument), _unread_variable_form(argument, reading)
        return ast.unparse(argument), _unread_form(argument, taken)
    return None


def _names_a_variable(node: ast.AST, reading: "_CallReading") -> bool:
    """Intent:
        Whether an expression names a variable the claim's domain binds.
    """
    return any(isinstance(n, ast.Name) and n.id in reading.domain for n in ast.walk(node))


def _domain_kinds(reading: "_CallReading") -> dict:
    """Intent:
        What each variable the claim's domain binds holds, as a kind
        (`kind_of_bound`).
    """
    from .._raise_reading import kind_of_bound
    return {name: kind_of_bound(bound) for name, bound in reading.domain.items()}


def _total_over_the_domain(node: ast.AST, reading: "_CallReading") -> bool:  # :draft
    """Intent:
        Whether an expression over the claim's variables is arithmetic
        that cannot fail at any point of the domain and gives a finite
        number there (`finite_number`): `x / 2`, `1 / (x * x + 1)`, and
        `1 / x` only where the domain keeps `x` away from zero; `not x`,
        `[x][0]` and `(x, 1)[0]` (`_total_with`).
    """
    return _total_with(node, _domain_kinds(reading), reading.taken)


def _total_with(node: ast.AST, kinds: dict, taken: frozenset) -> bool:  # :draft
    """Intent:
        Whether an expression over variables of `kinds` evaluates without
        raising: a finite number (`finite_number`); a constant
        (`_constant_value`); `not a`, with `a` read this way and a number,
        a constant or a display, none of which raises on its truth; a
        tuple or list display of items read this way; and such a display
        subscripted by an integer or truth value in range, every item
        evaluated first.
    """
    from .._raise_reading import finite_number
    if finite_number(node, kinds, None) is not None \
            or _constant_value(node, taken) is not _UNREAD:
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _total_with(node.operand, kinds, taken)
    if isinstance(node, (ast.Tuple, ast.List)):
        return not any(isinstance(item, ast.Starred) for item in node.elts) \
            and all(_total_with(item, kinds, taken) for item in node.elts)
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.Tuple, ast.List)):
        index = _constant_value(node.slice, taken)
        return type(index) in (int, bool) and -len(node.value.elts) <= index < len(node.value.elts) \
            and _total_with(node.value, kinds, taken)
    return False


def _unread_variable_form(node: ast.AST, reading: "_CallReading") -> str:  # :draft
    """Intent:
        Words for the form that leaves an expression over the claim's
        variables unread as arithmetic that cannot fail
        (`_total_over_the_domain`): the innermost part not read, in the
        order Python evaluates, whose own parts are all read.
    """
    kinds = _domain_kinds(reading)

    def read(part: ast.AST) -> bool:
        return _total_with(part, kinds, reading.taken)

    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.expr) and not read(child) \
                and not (isinstance(node, ast.Call) and child is node.func):
            return _unread_variable_form(child, reading)
    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        return f"a call of `{name}` on a variable" if name else "a call on a variable"
    if isinstance(node, ast.IfExp):
        return "a conditional on a variable"
    if isinstance(node, ast.BoolOp):
        return "`and` or `or` on a variable"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "`not` on a variable"
    if isinstance(node, ast.Compare):
        return "a comparison on a variable"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return "a power of a variable by anything but a small literal integer"
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
        return "a floor division or remainder by a divisor that is not a literal"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return "a division by a divisor not shown to stay away from zero"
    if isinstance(node, ast.BinOp):
        return "arithmetic on a variable not shown to stay within the largest float"
    return "an expression of a variable"


def _is_literal_arithmetic(node: ast.AST) -> bool:
    """Intent:
        Whether an expression is built of literals alone, with no name and
        no call, and no tuple or list: a literal, or arithmetic over them.
    """
    return not any(isinstance(n, (ast.Name, ast.Call, ast.Tuple, ast.List, ast.Compare))
                   for n in ast.walk(node))


def _hashes(value) -> bool:
    """Intent:
        Whether a constant read from a claim's call (`_constant_value`: a
        literal, a number, a tuple or a list of them) hashes; a list, or a
        tuple holding one, does not.
    """
    if isinstance(value, list):
        return False
    if isinstance(value, tuple):
        return all(_hashes(item) for item in value)
    return True


def _call_departs_from_domain(call: ast.Call, reading: _CallReading) -> bool:
    """Intent:
        Whether the call passes, in some parameter's place, a value other
        than the one the reading of the function stands for. Each argument
        is paired with the parameter it fills, by position or by keyword;
        an argument that fills no parameter of the function, or one
        already filled, departs. An argument that is its own parameter's
        name departs from nothing, and neither does the bare name of
        another variable the domain binds in the place of a parameter
        neither the body nor any wrapper reads (`f(x, x)` where nothing
        reads the second), nor an expression of the domain's variables
        there (`f(x, x / 2)`), which `_unread_argument` judges. Any other
        argument that names a variable departs (`f(-x)`, `f(x + 10)`,
        `f(y, x)`, `f(x=y, y=x)`). A starred tuple or list display fills
        the places its elements would.

        A constant (`_constant_value`) departs from nothing in the place
        of a parameter neither the body nor any wrapper on the way reads,
        whatever the domain binds that parameter to. In the place of a
        parameter the domain binds and something reads, it departs unless
        it is the number of the one point the domain binds (`for x in
        [-5, -1]`, `f(1)`, `f(1 + 1)`, `f("a")` depart). In the place of a
        parameter the domain does not bind, a literal or arithmetic over
        literals departs from nothing, and so does any other constant
        (`pi`, `max(1, 2)`, `(1, 2)`, `1 < 2`) where no wrapper on the way
        reads that parameter: the path to the raise is read with the
        parameter holding that value (`_scalar_constants`). A constant
        that does not hash departs where a wrapper on the way hashes its
        arguments.
    """
    params, domain, taken = reading.params, reading.domain, reading.taken
    pairs = [(params[index] if index < len(params) else None, argument)
             for index, argument in enumerate(_positional_arguments(call))]
    pairs += [(k.arg if k.arg in params else None, k.value) for k in call.keywords]
    filled = [param for param, _ in pairs]
    if None in filled or len(set(filled)) != len(filled):
        return True
    for param, argument in pairs:
        if isinstance(argument, ast.Name) and argument.id == param:
            continue
        if isinstance(argument, ast.Name) and argument.id in domain \
                and param in reading.unread:
            continue
        value = _constant_value(argument, taken)
        if value is _UNREAD:
            if param in reading.unread and _names_a_variable(argument, reading) \
                    and not any(isinstance(n, ast.Name) and n.id in taken
                                and n.id not in reading.domain for n in ast.walk(argument)):
                # an expression of the domain's variables where nothing
                # reads the parameter: whether it can fail to evaluate
                # is `_unread_argument`'s to say  :draft
                continue
            if any(isinstance(n, ast.Name) and n.id in taken for n in ast.walk(argument)):
                return True
            continue
        if reading.hashed and not _hashes(value):
            return True
        if param in reading.unread:
            continue
        if param in domain:
            point = domain[param]
            if not (_is_number(value) and isinstance(point, tuple) and len(point) == 2
                    and point[0] == point[1] == value):
                return True
        elif not _is_literal_arithmetic(argument) and not (
                param in reading.untouched
                and (value is None or type(value) in (int, float, bool, str, tuple, list))):
            return True
    return False


def _raises_read(fn, facts, exc_name: str | None, domain: dict | None,
                 max_callee_depth: int, missing: "dict | None" = None) -> ProofResult:
    """Intent:
        The derive reading of a `raises(...)` claim for the function's
        own parameters bound to `domain`, as `try_prove_raises` returns
        it once the call is known to be `f(...)`.
    """
    suspended = suspended_call_refusal(fn)
    if suspended is not None:
        return ProofResult("unliftable", sketch=suspended)

    unread = _unread_parameters(fn, facts, domain, missing=missing)
    listed = _listed_missing({p: b for p, b in (domain or {}).items()
                              if p not in unread})  # :draft
    if listed:
        return ProofResult("unliftable", sketch=(
            # :draft
            f"the domain lists the missing value{'s' if len(listed) > 1 else ''} "
            f"{', '.join(listed)}, and derive reads only the real points of a domain"))

    if facts.tree is not None and not any(isinstance(n, ast.Raise) for n in ast.walk(facts.tree)):
        return ProofResult("unliftable", sketch="no explicit raise statement "
                           "anywhere in this function, an exception implicit "
                           "in an arithmetic operation (division, sqrt of a "
                           "negative, ...) can't be proven this way; only an "
                           "explicit `if cond: raise ...` guard can")

    from ._base import innermost
    from ._conditioned import _CALL_CONSTANTS
    from ._float_reading import float_reading
    floats = float_reading(innermost(fn), facts.tree, list(facts.params),
                           _CALL_CONSTANTS.get() or {}, domain or {})
    if isinstance(floats, str):
        return ProofResult("unliftable", sketch=floats)
    conditioned = lift_conditioned(fn, facts, domain or {}, max_callee_depth=max_callee_depth)
    if conditioned is None:
        branch_sketch = _branch_pruning_sketch(fn, facts)
        if branch_sketch is not None:
            return ProofResult("unliftable", sketch=f"branch pruning couldn't "
                               f"settle which side runs under this domain: "
                               f"{branch_sketch}")
        return ProofResult("unliftable", sketch="function body is not derivable "
                           "in v1 even with branch pruning: contains a loop, "
                           "recursion, a non-scalar parameter, or the declared "
                           "domain doesn't settle which branch runs")
    if conditioned.kind == "value":
        return ProofResult("disproven", sketch="the function returns a value "
                           "under this domain rather than raising")
    cls = getattr(conditioned, "exc_class", None)
    why = getattr(conditioned, "exc_unread", None)
    if exc_name is None:
        if cls is not None and issubclass(cls, (Exception, SystemExit)):
            return ProofResult("proven", sketch=f"raises {cls.__name__} under this domain")  # :draft
        if cls is None and getattr(conditioned, "exc_halts", False):
            # :draft
            return ProofResult("proven", sketch=f"raises under this domain: the path ends "
                               f"in an exception whichever is raised first ({why})")
        if cls is not None:
            # :draft
            return ProofResult("undecided", sketch=f"raises {cls.__name__} under this "
                               f"domain, which is not an ordinary exception")
        # :draft
        return ProofResult("undecided", sketch=f"reaches a raise under this domain, but "
                           f"the path to it is not shown to finish: {why}")
    if cls is None:
        # :draft
        return ProofResult("undecided", sketch="raises under this domain, but the "
                           "exception type couldn't be determined"
                           + (f": {why}" if why else ""))
    from ..conjecture import _resolve_exception_type
    try:
        claimed = _resolve_exception_type(exc_name, fn)
    except Exception:
        claimed = None
    if claimed is None:
        # :draft
        return ProofResult("undecided", sketch=f"raises {cls.__name__} under this domain, "
                           f"but `{exc_name}` does not resolve to an exception class")
    if issubclass(cls, claimed):
        return ProofResult("proven", sketch=f"raises {cls.__name__} under this domain")  # :draft
    # :draft
    return ProofResult("disproven", sketch=f"raises {cls.__name__}, "
                       f"not the claimed {exc_name}")
