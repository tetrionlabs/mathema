# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Claim suggestion: propose candidate claims for a function from its
own structure, without running or proving anything.

`suggest_claims()` is the whole public surface, the battery of
structural detectors behind `mathema.check()`'s default claim set and
the CLI's suggestions, plus the YAML writer that appends suggestions to
the declared layer (`write=True`). Declares, never verifies: every
suggestion is a `Conjecture` a later adjudication pass gets to settle.
"""
from __future__ import annotations

import math

import ast
import dataclasses
import os

from . import families as _families
from .analysis import effective_facts
from .conjecture import claim
from .records import _EXC_TYPES
from .spec import declare, merge_entries, write_yaml
from .runtime_types import SEQUENCE_KINDS


def _fmt_num(v: float) -> str:
    """A bound endpoint as short claim text: an integer-valued float
    drops its `.0` (`0`, `-1`), everything else keeps its repr."""
    return str(int(v)) if float(v).is_integer() else repr(v)


def _bound_claim_text(call: str, lo, hi, closed_lo, closed_hi) -> str:
    """Render a return-bound marker as claim text: a two-sided chain
    (`0 <= f(x) <= 1`) when both ends are finite, a one-sided inequality
    (`f(x) > 0`) when the marker leaves a side unbounded. `<=`/`>=` for a
    closed end, `<`/`>` for an open one."""
    if lo is not None and hi is not None:
        return (f"{_fmt_num(lo)} {'<=' if closed_lo else '<'} {call} "
                f"{'<=' if closed_hi else '<'} {_fmt_num(hi)}")
    if lo is not None:
        return f"{call} {'>=' if closed_lo else '>'} {_fmt_num(lo)}"
    if hi is not None:
        return f"{call} {'<=' if closed_hi else '<'} {_fmt_num(hi)}"
    return ""


def _numeric_const(node):
    """The float value of a numeric-literal AST node (an int/float
    Constant, or its unary minus), else None. A bool is not numeric
    here."""
    if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _numeric_const(node.operand)
        return -inner if inner is not None else None
    return None


def _clamp_bounds(node) -> tuple | None:
    """`(lo, hi)` when node is a two-sided numeric clamp, `min(hi,
    max(lo, x))` or `max(lo, min(hi, x))`, with literal bounds, else
    None. This is the code itself pinning its output to an interval, read
    structurally, nothing inferred beyond the literals present."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ("min", "max") and len(node.args) == 2):
        return None
    outer = node.func.id
    outer_lits = [c for c in (_numeric_const(a) for a in node.args)
                  if c is not None]
    inners = [a for a in node.args if _numeric_const(a) is None]
    if len(outer_lits) != 1 or len(inners) != 1:
        return None
    inner = inners[0]
    if not (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
            and inner.func.id in ("min", "max") and inner.func.id != outer
            and len(inner.args) == 2):
        return None
    inner_lits = [c for c in (_numeric_const(a) for a in inner.args)
                  if c is not None]
    if len(inner_lits) != 1:
        return None
    a, b = outer_lits[0], inner_lits[0]
    return (min(a, b), max(a, b))


def bound_annotation_hint(fn, facts=None) -> str | None:
    """A hedged nudge to annotate a bounded-looking return, or None. When
    the body clamps its result to a literal `[lo, hi]` but the return
    carries no bound marker, annotating it (`-> InRange(lo, hi)`) lets
    mathema state and check the bound (the `returns_in_range` suggestion
    fires once the marker is there). No prose is read and nothing is
    guessed beyond the literal clamp the code itself performs, so this is
    a direction to annotate, never a claim mathema invents."""
    if facts is None:
        try:
            facts = effective_facts(fn)
        except Exception:
            return None
    if facts.tree is None:
        return None
    from .types import return_bound
    if return_bound(fn) is not None:
        return None                                    # already annotated
    for node in ast.walk(facts.tree):
        if isinstance(node, ast.Return) and node.value is not None:
            bounds = _clamp_bounds(node.value)
            if bounds is not None:
                lo, hi = _fmt_num(bounds[0]), _fmt_num(bounds[1])
                return (f"the return is clamped to [{lo}, {hi}] but is not "
                        f"annotated; for mathema to state and check the output "
                        f"bound, annotate it: -> InRange({lo}, {hi})")
    return None


def _raise_guard_types(fdef, params: list[str]) -> dict[str, str]:
    """Intent:
        Per parameter, the exception class name raised by its own
        `if ...: raise ExcType(...)` guard, when one exists and the
        type is in records._EXC_TYPES's known vocabulary.

    Notes:
        Mirrors analysis._guards()'s own If/Raise walk, but captures
        the exception type name instead of just "raise"/"assert"/
        "clamp"/"none". Only the first guard found per parameter is
        used, matching _guards()'s own first-wins behavior.
    """
    pset = set(params)
    out: dict[str, str] = {}

    def names_in(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & pset

    for node in ast.walk(fdef):
        if isinstance(node, ast.If):
            for stmt in node.body:
                if isinstance(stmt, ast.Raise) and stmt.exc is not None:
                    exc = stmt.exc
                    name = (exc.func.id if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name)
                           else exc.id if isinstance(exc, ast.Name) else None)
                    if name in _EXC_TYPES:
                        for p in names_in(node.test):
                            out.setdefault(p, name)
    return out



def _value_guarded(fdef, params: list[str]) -> set:
    """Intent:
        The parameters an `if ...: raise` guard compares by value (an
        order or an equality), which can cut real numbers out of the
        working domain; a guard that only tests for nan, None or
        emptiness cuts no real number.
    """
    pset = set(params)
    out: set = set()
    for node in ast.walk(fdef):
        if not (isinstance(node, ast.If) and any(
                isinstance(stmt, ast.Raise) for stmt in node.body)):
            continue
        for part in ast.walk(node.test):
            if not isinstance(part, ast.Compare):
                continue
            sides = [part.left, *part.comparators]
            self_test = len({ast.dump(side) for side in sides}) == 1
            if not self_test and not all(
                    isinstance(op, (ast.Is, ast.IsNot)) for op in part.ops):
                out |= {n.id for n in ast.walk(part)
                        if isinstance(n, ast.Name)} & pset
    return out


def _resolvable(ref: str) -> bool:
    """Whether a dotted function reference imports here, so a
    suggestion never names a binding the machine cannot honor."""
    try:
        from .conjecture import _resolve_func_ref
        return _resolve_func_ref(ref) is not None
    except Exception:
        return False


def _sole_delegation(fn, facts) -> str | None:
    """The dotted key of the one project function fn is EQUIVALENT to,
    when fn's whole body is a single `return core(<its own params>)` to
    exactly one project function, passing its parameters straight through
    in order, else None. This is the cross-implementation family authors
    write by hand (`let g = pkg.mod.core, f =:= g`) but the shape battery
    never proposes: a vectorised wrapper delegating to a scalar core is
    pinned to the core it was built on, via mathema's own function-
    equivalence relation. A body that reshapes, reorders, or partially
    applies its arguments, or does more than the one call, is not
    matched, so the equivalence it would suggest cannot be a false
    lead."""
    from .inventory import function_dependencies
    deps = [d for d in function_dependencies(fn, facts)
            if d.get("kind") == "function" and d.get("key") and d.get("form")]
    if len(deps) != 1:
        return None
    key, name = deps[0]["key"], deps[0].get("name")
    stmts = list(facts.tree.body)
    if (stmts and isinstance(stmts[0], ast.Expr)
            and isinstance(getattr(stmts[0], "value", None), ast.Constant)):
        stmts = stmts[1:]                              # drop a docstring
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return):
        return None
    call = stmts[0].value
    if not isinstance(call, ast.Call) or call.keywords:
        return None
    func = call.func
    called = (func.id if isinstance(func, ast.Name)
              else func.attr if isinstance(func, ast.Attribute) else None)
    arg_names = ([a.id for a in call.args]
                 if all(isinstance(a, ast.Name) for a in call.args) else None)
    if called != name or arg_names != facts.params:
        return None
    return key


# inverse-pair naming: a function whose name is one of these has a mate
# whose function would invert it. Bidirectional pairs are listed both
# ways; a few (parse) have several plausible mates. The to_X/from_X
# prefix pair is handled by _inverse_mate_names, not the table.
_INVERSE_MATES = {
    "encode": ("decode",), "decode": ("encode",),
    "dumps": ("loads",), "loads": ("dumps",),
    "dump": ("load",), "load": ("dump",),
    "serialize": ("deserialize",), "deserialize": ("serialize",),
    "marshal": ("unmarshal",), "unmarshal": ("marshal",),
    "pack": ("unpack",), "unpack": ("pack",),
    "compress": ("decompress",), "decompress": ("compress",),
    "escape": ("unescape",), "unescape": ("escape",),
    "quote": ("unquote",), "unquote": ("quote",),
    "zip": ("unzip",), "unzip": ("zip",),
    "format": ("parse",), "render": ("parse",), "unparse": ("parse",),
    "parse": ("format", "render", "unparse"),
}


def _inverse_mate_names(name: str) -> set:
    """Candidate names whose function would invert `name`: the naming
    table plus the `to_X`/`from_X` prefix pair."""
    mates = set(_INVERSE_MATES.get(name, ()))
    if name.startswith("to_"):
        mates.add("from_" + name[len("to_"):])
    if name.startswith("from_"):
        mates.add("to_" + name[len("from_"):])
    return mates


def _inverse_sibling(fn, facts) -> str | None:
    """The dotted key of a sibling function whose name inverts fn's
    (encode/decode, dumps/loads, to_X/from_X, ...), found in fn's own
    module, else None. This is the round-trip pair the shape battery
    never proposes: the inverse is not a callee, so function_dependencies
    does not reach it, and it is enumerated from the module directly."""
    import inspect
    import sys
    mates = _inverse_mate_names(getattr(fn, "__name__", ""))
    if not mates:
        return None
    mod = sys.modules.get(getattr(fn, "__module__", None))
    if mod is None:
        return None
    for name in sorted(mates):
        obj = getattr(mod, name, None)
        if (inspect.isfunction(obj)
                and getattr(obj, "__module__", None) == mod.__name__
                and obj is not fn):
            return f"{obj.__module__}.{obj.__qualname__}"
    return None


def _sum_like_fold(fn, facts):
    """The fold lift when the function is a plain accumulation (both
    update weights identically 1), else None: the gate for the
    order-insensitive suggestions, whose claims are only worth asking
    about a fold that treats every element alike."""
    try:
        import sympy

        from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
        from .symbolic._fold import lift_fold
        fold = _with_timeout(lambda: lift_fold(fn, facts),
                             FAST_TIMEOUT_SECONDS)
        if fold is None or fold.seq_param is None:
            return None
        if sympy.simplify(fold.coeff_item - 1) != 0:
            return None
        if sympy.simplify(fold.coeff_acc - 1) != 0:
            return None
        return fold
    except TimeoutError:
        return None
    except Exception:
        return None


def _loop_closed_form(fn, facts) -> "tuple[str, str] | None":
    """The compact closed form of a pure-sum scalar loop, as claim
    text with the premise (possibly empty) that keeps every trip count
    nonnegative, or None. This is where the well-known series land: the sum
    of the first n integers suggests `f(n) == n*(n + 1)/2`, squares
    suggest the cubic, a constant body suggests the product, each
    proven by the same machinery that closed it. Only a SMALL closed
    form is suggested; a page of algebra teaches nothing."""
    if not getattr(facts, "loops", None):
        return None
    if any(k in SEQUENCE_KINDS for k in facts.param_kinds.values()):
        return None
    try:
        import sympy

        from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
        from .symbolic._sum import lift_sum

        def build():
            sl = lift_sum(fn, facts)
            if sl is None or isinstance(sl.expr, tuple):
                return None
            closed = sl.expr.doit()
            # a range(t) loop runs max(t, 0) times; the closed form is
            # stated where every trip count is nonnegative
            trips = sorted({a for m in closed.atoms(sympy.Max)
                            if len(m.args) == 2 and 0 in m.args
                            for a in m.args if a != 0}, key=str)
            closed = sympy.simplify(closed.replace(
                lambda e: isinstance(e, sympy.Max) and len(e.args) == 2
                and 0 in e.args,
                lambda e: next(a for a in e.args if a != 0)))
            if closed.has(sympy.Sum) or closed.has(sympy.Piecewise) \
                    or closed.has(sympy.Max):
                return None
            names = {sym.name for sym in closed.free_symbols}
            if not names <= set(facts.params):
                return None
            if sympy.count_ops(closed) > 12:
                return None
            premise = " and ".join(f"{str(t).replace('**', '^')} >= 0"
                                   for t in trips)
            return str(closed).replace("**", "^"), premise
        return _with_timeout(build, FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    except Exception:
        return None


def _homogeneous_degree_one(fn, facts, operands=None,
                            held=None) -> bool:
    """Whether the lift satisfies f(c*x, ...) == c*f(x, ...)
    symbolically in the parameters `operands` (every parameter by
    default), each parameter in `held` fixed at the literal its default
    node spells, checked under the fast wall-clock cap. False on any
    doubt (no lift, tuple return, a default that is no literal,
    timeout, sympy stall): the caller only SUGGESTS the equivariance
    claim when adjudication will land it as a proof, so the battery
    adds signal, never noise."""
    try:
        import sympy

        from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
        from .symbolic import lift
        lifted = lift(fn, facts)
        if lifted is None or isinstance(lifted.expr, tuple):
            return False
        names = set(facts.params if operands is None else operands)
        fixed = {name: sympy.nsimplify(ast.literal_eval(node))
                 for name, node in (held or {}).items()}
        expr = lifted.expr.subs({sy: fixed[sy.name]
                                 for sy in lifted.expr.free_symbols
                                 if sy.name in fixed}, simultaneous=True)
        syms = [sy for sy in expr.free_symbols if sy.name in names]
        if not syms:
            return False
        c = sympy.Symbol("_mathema_scale", positive=True)
        scaled = expr.subs({sy: c * sy for sy in syms}, simultaneous=True)
        return _with_timeout(
            lambda: sympy.simplify(scaled - c * expr) == 0,
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return False
    except Exception:
        return False


def _swappable_operands(facts) -> "tuple[list, dict] | None":
    """Intent:
        The parameters a suggestion may move between call slots, swap,
        scale or transform: those passed by position, in order, with
        every keyword-only parameter held at its default by leaving it
        out of the call. Returned as `(operands, held)`, `held` mapping
        each keyword-only parameter to its default's expression node;
        None when a keyword-only parameter has no default, so no call
        can leave it out.
    """
    from .analysis import keyword_only_params
    held = keyword_only_params(facts)
    if any(node is None for node in held.values()):
        return None
    return [p for p in facts.params if p not in held], held


def _declared_intervals(fn, facts) -> dict:
    """Intent:
        `{param: (lo, hi)}` for every parameter the signature or a guard
        declares a single real interval for (a sequence's entries by
        the interval its guard admits for each, a space `[lo, hi]^n` by
        its entries' interval); a parameter with no such declared
        domain is absent.
    """
    from .conjecture import _guard_interval
    from .types import domain_from_signature
    try:
        declared = domain_from_signature(fn)
    except Exception:
        return {}
    out: dict = {}
    for p in facts.params:
        bound = declared.get(p)
        if bound is not None and getattr(bound, "dims", ()):
            # a space such as [0, 1]^n: the interval each entry lies in
            bound = dataclasses.replace(bound, dims=())
        found = _guard_interval(bound)
        if found is not None:
            out[p] = (found[0], found[1])
    return out


def _widest_piece(fn, p: str) -> "tuple | None":
    """Intent:
        `(lo, hi, closed_lo, closed_hi)` of the widest interval of a
        parameter whose declared
        domain (or entry domain) is a union of several real intervals,
        or None when it is not such a union.
    """
    from .types import domain_from_signature
    try:
        bound = domain_from_signature(fn).get(p)
    except Exception:
        return None
    pieces = getattr(bound, "pieces", None)
    if not pieces or len(pieces) < 2 or getattr(bound, "base_type",
                                                "R") != "R":
        return None
    from .conjecture import _guard_interval
    spans = []
    for part in pieces:
        found = _guard_interval(part)
        if found is None:
            return None
        spans.append(found)
    return max(spans, key=lambda ab: ab[1] - ab[0])


def _num_words(value) -> str:
    """A bound as written: a whole number without a decimal point, any
    other number by its shortest exact float spelling, never rounded."""
    import sympy
    if value is sympy.oo or value == math.inf:
        return "oo"
    if value is -sympy.oo or value == -math.inf:
        return "-oo"
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return repr(number)


def _open_entries(fn, p: str) -> "tuple | None":
    """`(lo, hi, closed_lo, closed_hi)` of a parameter's declared entry
    interval when it is open at an end, else None."""
    from .conjecture import _guard_interval
    from .types import domain_from_signature
    try:
        bound = domain_from_signature(fn).get(p)
    except Exception:
        return None
    if bound is not None and getattr(bound, "dims", ()):
        import dataclasses
        bound = dataclasses.replace(bound, dims=())
    found = _guard_interval(bound)
    if found is None or (found[2] and found[3]):
        return None
    return found


def _interval_words(bounds) -> str:
    lo, hi = bounds[0], bounds[1]
    closed_lo = bounds[2] if len(bounds) > 2 else True
    closed_hi = bounds[3] if len(bounds) > 3 else True
    return (("[" if closed_lo and not math.isinf(lo) else "(")
            + f"{_num_words(lo)}, {_num_words(hi)}"
            + ("]" if closed_hi and not math.isinf(hi) else ")"))


def _mirror_binding(bounds) -> "str | None":
    """Intent:
        The `for p in [a, b], ` prefix keeping both p and -p inside a
        declared interval, "" when nothing is declared, None when only a
        point would stay inside.
    """
    if bounds is None:
        return ""
    lo, hi = bounds
    a, b = max(lo, -hi), min(hi, -lo)
    if not a < b:
        return None
    return "for {p} in " + _interval_words((a, b)) + ", "


def _scale_factor_range(factors, domains) -> "tuple | None":
    """Intent:
        The part of the factor interval `factors` for which c * x stays
        inside each declared interval for every x in it (both ends of
        the interval, since c * x is linear in x), the whole of
        `factors` when nothing is declared, or None when only a point
        or nothing remains.
    """
    lo_c, hi_c = factors
    for bounds in domains:
        if bounds is None:
            continue
        lo, hi = bounds
        for x in (lo, hi):
            if math.isinf(x):
                # c * x runs off to the same infinity only for c >= 0
                lo_c = max(lo_c, 0.0)
                continue
            if x == 0:
                if not lo <= 0 <= hi:
                    return None
                continue
            # lo <= c * x <= hi, for either sign of x
            first, second = sorted((lo / x, hi / x))
            lo_c, hi_c = max(lo_c, first), min(hi_c, second)
    if not lo_c < hi_c:
        return None
    return (lo_c, hi_c)


def _shared_binding(domains) -> "tuple | None":
    """Intent:
        The interval every declared domain admits (both arguments of a
        swap bound to it), (-inf, inf) when none is declared, None when
        they share no interval of positive width.
    """
    lo, hi = -math.inf, math.inf
    for bounds in domains:
        if bounds is not None:
            lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return (lo, hi) if lo < hi else None


def _shift_binding(offsets, bounds) -> "tuple | None":
    """Intent:
        `(entries, offsets)` so that every entry plus every offset stays
        inside a declared entry interval: nothing declared keeps the
        offsets and binds no entries (None); a bounded interval of width
        w binds the entries to its middle half and the offsets to
        [-w/4, w/4]; an interval unbounded on one side keeps the entries
        and the offsets that move toward the open side. None overall
        when no offset but zero would do.
    """
    if bounds is None:
        return None, offsets
    lo, hi = bounds
    if math.isinf(lo) and math.isinf(hi):
        return None, offsets
    if math.isinf(hi):
        return None, (max(offsets[0], 0.0), offsets[1])
    if math.isinf(lo):
        return None, (offsets[0], min(offsets[1], 0.0))
    quarter = (hi - lo) / 4
    if not quarter > 0:
        return None
    return ((lo + quarter, hi - quarter),
            (max(offsets[0], -quarter), min(offsets[1], quarter)))


def _family_suggestions(family, fn, facts) -> tuple:
    """Intent:
        `(targets, route)`: the parameters `family`'s suggestion gate
        names for `fn` and the route its suggestions declare, none for a
        family with no gate. A package whose gate or route raises
        suggests nothing, with a warning naming the package and the
        exception.
    """
    try:
        gate = _families._attribute(family, "suggest_targets")
        if gate is None:
            return [], None
        answer = _families._guarded(family, "suggest_targets",
                                    lambda: _families._read_all(gate(fn, facts)))
        targets = _families._contract(family, _families._target_names, answer,
                                      "suggest_targets")
        if not targets:
            return [], None
        route = _families._guarded(family, "suggested_route",
                                   lambda: family.suggested_route())
    except _families._PackageRaised as raised:
        import warnings
        warnings.warn(f"mathema: {raised.package} raised "  # :draft
                      f"{type(raised.error).__name__} in its claim family's "
                      f"{raised.call}(): {raised.error}; its claims are not "
                      f"suggested", stacklevel=2)
        return [], None
    return targets, route


def suggest_claims(fn, facts=None, extensive: bool = False, write: bool = False,
                   key: str | None = None, root: str = ".") -> list:
    """Intent:
        Suggest candidate claims for fn: monotonicity, affine-ness, and
        convexity per real scalar parameter; symmetry (even/odd) and
        idempotence per real scalar parameter when the return value is
        also scalar; commutativity and associativity when fn takes
        exactly two real scalar parameters by position and returns one;
        determinism (and seeded reproducibility where randomness is detected); numerical stability; is_pole_safe[param]/
        is_number_set_safe[param] when fn's own body actually calls
        something whose real domain a declared bound could be checked
        against; and, for a function whose first parameter is a
        sequence and the rest are scalar, a lower and upper bound
        against min/max(xs), permutation-invariance, scale-equivariance,
        and translation-equivariance; a raises(...) claim per guarded
        parameter, bound to the region where its guard raises (none
        when that region cannot be stated).

    Notes:
        Declares, never verifies. Nothing here is run or proven.
        Every call passes a keyword-only parameter by keyword
        (`analysis.call_text`), except in a suggestion that swaps,
        scales or transforms arguments, which moves only the positional
        operands and leaves each keyword-only parameter at its default
        (`_swappable_operands`); a keyword-only parameter with no
        default rules those suggestions out.
        Monotonicity/affine-ness/convexity/numerical-stability all use
        route="best": check_conjectures() attempts a proof first and
        falls back to an empirical route only when derive can't decide,
        rather than this function pre-guessing a route from fn's own
        liftability at suggestion time. The registered claim families
        for these names (mathema.claim_families.
        _register_builtin_claim_families) are what a fallback actually
        reaches, a
        probe:algorithmic pairwise/finite-difference technique for the
        first four, a domain_hazards-based derive check for numerical
        stability, so extensive= no longer changes which route these
        five get suggested under; it still reaches check_conjectures()'s
        own derive attempt at adjudication time, the same as for any
        other route="best" claim, once a caller actually runs check().
        The safety predicates are suggested under the route their own
        registered family supports: every member with an empirical
        half cascades (route="best").
        Permutation-invariance, scale- and translation-equivariance
        have no symbolic form at all; each is expressed in the same
        claim grammar via Conjecture's own funcs={} extension point,
        binding an extra function letter to a plain Python closure over
        fn, rather than a new grammar primitive (probe and derive share
        one grammar; only how a claim gets proved differs).
        write=True appends to <root>/claims/<key>.claims.yaml,
        the declared layer load_declared() actually scans, not
        .mathema/declared/..., which load_declared() skips.
    """
    if facts is None:
        try:
            facts = effective_facts(fn)
        except Exception:
            return []
    if facts.tree is None:
        # a doc-only Facts (no real source available, e.g. a C builtin
        # like math.atan) has nothing raises(...)-guard detection or a
        # lift attempt could read, caller-supplied facts skip the
        # effective_facts() call above entirely, so this can't rely on
        # that try/except alone.
        return []
    scalar_params = [p for p in facts.params if facts.param_kinds.get(p) == "scalar"]
    from .analysis import call_text, keyword_only_params
    call = call_text(facts)
    # a swap or transform moves only the positional operands, calling
    # f with every keyword-only parameter at its default
    moved = _swappable_operands(facts)
    operands, held = moved if moved is not None else ([], {})
    scalar_operands = [p for p in operands if p in scalar_params]
    declared = _declared_intervals(fn, facts)
    # the working domain a parameter's own raise guards leave, which
    # every suggestion binding that parameter stays inside
    cut = _guard_cut_domains(fn, facts, declared)
    declared = {q: v for q, v in declared.items() if q not in cut}
    made: dict = {}

    def _made(text: str, **kw):
        made[kw.get("name")] = (text, kw)
        return claim(text, **kw)
    out = []
    for p in scalar_params:
        out.append(_made(f"d({call}, {p}) >= 0", name=f"monotonic_increasing[{p}]",
                         source="mathema", route="best"))
        out.append(_made(f"d({call}, {p}) <= 0", name=f"monotonic_decreasing[{p}]",
                         source="mathema", route="best"))
        out.append(_made(f"d({call}, {p}, {p}) == 0", name=f"affine[{p}]",
                         source="mathema", route="best"))
        out.append(_made(f"d({call}, {p}, {p}) >= 0", name=f"convex[{p}]",
                         source="mathema", route="best"))
        out.append(_made(f"d({call}, {p}, {p}) <= 0", name=f"concave[{p}]",
                         source="mathema", route="best"))

    # Bound from a return-type marker: an annotated return
    # (`-> Probability`, `-> InRange(0, 1)`, `-> UnitBall`) states the
    # output bound directly, the value/bound family authors write by
    # hand. The input domain a parameter marker implies is applied
    # separately by check()'s type_probes, so this claim carries only the
    # output bound; because a bound falsifies on a missing (nan) return,
    # it is also the explicit "the output is present" statement.
    from .types import return_bound
    rb = return_bound(fn)
    if rb is not None:
        bound_text = _bound_claim_text(call, *rb)
        if bound_text:
            out.append(_made(bound_text, name="returns_in_range",
                             source="mathema", route="best"))

    numeric_return = facts.returns_kind == "scalar"
    if len(operands) == 1 and scalar_operands and numeric_return:
        p = scalar_operands[0]
        # f(-p) stays inside a declared [lo, hi] only for p in
        # [max(lo, -hi), min(hi, -lo)]; f(f(p)) reaches the function's
        # own output, whose range nothing states
        mirrored = _mirror_binding(declared.get(p))
        if p in cut:
            symmetric = _set_words(_mirrored_set(cut[p]))
            mirrored = (None if symmetric is None
                        else "for {p} in " + symmetric + ", ")
        if mirrored is not None:
            out.append(_made(f"{mirrored.format(p=p)}f(-{p}) == f({p})",
                             name="even", source="mathema", route="best"))
            out.append(_made(f"{mirrored.format(p=p)}f(-{p}) == -f({p})",
                             name="odd", source="mathema", route="best"))
        # over the whole working domain: an output that leaves it makes
        # f(f(p)) a call outside it, which falsifies with that witness
        whole = (f"for {p} in {_interval_words(declared[p])}, "
                 if p in declared else "")
        if p in cut:
            words = _set_words(cut[p])
            whole = f"for {p} in {words}, " if words else ""
        out.append(_made(f"{whole}f(f({p})) == f({p})", name="idempotent",
                         source="mathema", route="best"))
    closed_form = (_loop_closed_form(fn, facts)
                   if facts.params
                   and facts.returns_kind in ("scalar", "int")
                   and all(facts.param_kinds.get(q) in ("scalar", "int")
                           for q in facts.params) else None)
    if closed_form is not None:
        text, premise = closed_form
        out.append(_made((f"assuming {premise}, " if premise else "")
                         + f"{call} == {text}",
                         name="closed_form", source="mathema",
                         route="best"))
    if (scalar_operands and len(scalar_operands) == len(operands)
            and numeric_return
            and _homogeneous_degree_one(fn, facts, operands, held)):
        aux = "c" if "c" not in facts.params else "aux_c"
        args = ", ".join(operands)
        scaled_args = ", ".join(f"{aux}*{q}" for q in operands)
        factor = _scale_factor_range((0.1, 10.0), [
            declared.get(q) if q not in cut else _single_interval(cut[q])
            for q in operands])
        if any(q in cut and _single_interval(cut[q]) is None
               for q in operands):
            factor = None
        if factor is not None:
            out.append(_made(
                f"let {aux} be {_interval_words(factor)}, "
                f"f({scaled_args}) == {aux}*f({args})",
                name="scale_equivariant", source="mathema", route="best"))
    if len(operands) == 2 and len(scalar_operands) == 2 and numeric_return:
        p1, p2 = operands
        # swapping puts each argument in the other's slot: both are
        # bound to where both slots admit them
        shared = _shared_binding([declared.get(p1), declared.get(p2)])
        if p1 in cut or p2 in cut:
            both = _whole(cut.get(p1)) & _whole(cut.get(p2))
            if declared.get(p1):
                both &= _as_set(declared[p1])
            if declared.get(p2):
                both &= _as_set(declared[p2])
            words = _set_words(both)
            shared = None
            if words:
                out.append(_made(f"for {p1} in {words}, {p2} in {words}, "
                                 f"f({p1}, {p2}) == f({p2}, {p1})",
                                 name="commutative", source="mathema",
                                 route="best"))
        if shared is not None:
            bind = (f"for {p1} in {_interval_words(shared)}, "
                    f"{p2} in {_interval_words(shared)}, "
                    if p1 in declared or p2 in declared else "")
            out.append(_made(f"{bind}f({p1}, {p2}) == f({p2}, {p1})",
                             name="commutative", source="mathema",
                             route="best"))
        # over the whole working domain, the third argument c in the
        # second slot's: an inner result that leaves it is a call
        # outside it, which falsifies with that witness
        aux = "c" if "c" not in facts.params else "aux_c"
        if p1 in cut or p2 in cut:
            sets = {q: (cut[q] if q in cut else _as_set(declared[q])
                        if q in declared else _whole(None)) for q in (p1, p2)}
            words = {q: _set_words(sets[q]) for q in (p1, p2)}
            if all(words.values()):
                out.append(_made(
                    f"for {p1} in {words[p1]}, {p2} in {words[p2]}, "
                    f"let {aux} be {words[p2]}, f(f({p1}, {p2}), {aux}) == "
                    f"f({p1}, f({p2}, {aux}))",
                    name="associative", source="mathema", route="best"))
        elif p1 in declared or p2 in declared:
            spans = {q: declared.get(q, (-math.inf, math.inf))
                     for q in (p1, p2)}
            third = spans[p2] if p2 in declared else (-5, 5)
            bind = ", ".join(f"{q} in {_interval_words(spans[q])}"
                             for q in (p1, p2))
            prefix = (f"for {bind}, let {aux} be {_interval_words(third)}, ")
        else:
            prefix = f"let {aux} be [-5, 5], "
        if not (p1 in cut or p2 in cut):
            out.append(_made(f"{prefix}f(f({p1}, {p2}), {aux}) == "
                             f"f({p1}, f({p2}, {aux}))",
                             name="associative", source="mathema",
                             route="best"))

    # f(...) == f(...) genuinely re-evaluates fn twice with the same
    # synthesized arguments on the probe route (check_conjectures shares
    # one env per trial), the same non-determinism check probe()'s old
    # hardcoded battery ran unconditionally. On the derive route a
    # lifted function proves this trivially, honestly: lifting already
    # assumes purity.
    agree = call
    out.append(_made(f"{agree} == {agree}", name="is_deterministic",
                     source="mathema", route="best"))
    # the mutation member rides the same ceremonial law (the family's
    # own halves adjudicate; the law text never compiles): does calling
    # the function mutate an argument, a global, or module state?
    if not _default_side_effects(fn):
        out.append(_made(f"{agree} == {agree}", name="is_state_safe",
                         source="mathema", route="best"))
    if any("randomness" in e for e in facts.effects):
        # the weaker stateless member is only worth asking where
        # randomness structurally exists: reproducible up to the seed
        out.append(_made(f"{agree} == {agree}", name="is_reproducible",
                         source="mathema", route="best"))

    # numerical stability is accuracy: whether the float result agrees
    # with the exact value of the mathematics, stated through the bound
    # helper mathema.f.accurate (by dotted path, so the claim survives
    # the declared store's round trip); the is_numerically_stable family
    # executes it point by point.
    # accuracy is read for a function computing a number from numbers:
    # one parameter at least holds a number or a container of them, and
    # the return annotation, when there is one, names a number
    # mathema.f.accurate passes the drawn arguments by position, so a
    # keyword-only parameter has no slot in its call
    if _computes_a_number(fn, facts) and not keyword_only_params(facts):
        out.append(_made(f"g(f, {', '.join(facts.params)}) == 1", name="is_numerically_stable",
                         source="mathema", route="best", funcs={"g": "mathema.f.accurate"}))

    # the definedness region as its own named claim: adjudicated by
    # region equivalence against the current body (the is_defined
    # family), and referenceable from other claims via `assuming
    # is_defined`. Only single-conjunct regions are suggested, a
    # claim statement is one relation.
    from .conjecture import _definedness_region
    try:
        region = _definedness_region(fn, facts)
    except Exception:
        region = []
    for i, conjunct in enumerate(region):
        # one claim per conjunct: a single-piece region is plain
        # `is_defined`; a multi-piece region numbers its parts
        # (`is_defined[1]`, ...), each adjudicated by membership in
        # the freshly computed region
        name = "is_defined" if len(region) == 1 else f"is_defined[{i + 1}]"
        try:
            out.append(_made(conjunct, name=name, source="mathema",
                             route="derive"))
        except Exception:
            # a region claim() can't state simply isn't suggested
            pass

    # The computation-safety predicates, gated per registered
    # family: each SafetyFamily names the parameters it is
    # structurally relevant for (is_number_set_safe only where the body
    # passes the parameter to a restricted-domain builtin,
    # is_pole_safe only where the fast-path lift finds a pole,
    # is_missing_safe only where an explicit raising missing-guard
    # exists), and the suggested route is read off what the family
    # actually registers, a member with an empirical half cascades
    # (route="best"), a derive-only member never pretends a fallback
    # exists (route="derive"). Registration order fixes the
    # suggestion order.
    for family_name, family in _families.families().items():
        targets, route = _family_suggestions(family, fn, facts)
        for p in targets:
            out.append(_made(f"{family_name}({p})",
                             name=f"{family_name}[{p}]",
                             source="mathema", route=route))

    # Structure predicate from a shape marker: a square-matrix return
    # (`-> Mat("n", "n")`) makes `is_symmetric(f(...))` worth offering,
    # the value/structure family the shape battery cannot state. Only the
    # canonical property is proposed, not the whole matrix-property cross-
    # product, and only when a matrix parameter exists to feed it.
    from .types import matrix_param_names, shapes_from_signature
    ret_shape = shapes_from_signature(fn).get("return")
    mat_params = [p for p in facts.params if p in matrix_param_names(fn)]
    if (mat_params and ret_shape is not None and len(ret_shape.dims) == 2
            and ret_shape.dims[0] == ret_shape.dims[1]):
        try:
            out.append(_made(f"is_symmetric({call})", name="is_symmetric",
                             source="mathema", route="best"))
        except Exception:
            pass

    # Single-delegate core: a wrapper whose whole body is `return
    # core(<its own params>)` to exactly one project function is pinned
    # to that core with `let g = pkg.mod.core, f =:= g`, mathema's own
    # function-equivalence relation, the cross-implementation family the
    # shape battery never proposes.
    core_key = _sole_delegation(fn, facts)
    if core_key is not None and _resolvable(core_key):
        g = next((c for c in "ghk" if c not in facts.params), "g")
        try:
            out.append(_made(f"let {g} = {core_key}, f =:= {g}",
                             name="equivalent_to_core", source="mathema",
                             route="best"))
        except Exception:
            pass

    # Round-trip / inverse: a function with an inverse sibling
    # (encode/decode, dumps/loads, to_X/from_X) earns `g(f(x)) == x`, the
    # most-used property-based-testing pattern, which the shape battery
    # never proposes. Restricted to a single parameter, since g(f(x)) == x
    # recovers exactly one argument.
    if len(facts.params) == 1:
        inv_key = _inverse_sibling(fn, facts)
        if inv_key is not None and _resolvable(inv_key):
            x = facts.params[0]
            g = next((c for c in "ghk" if c not in facts.params), "g")
            try:
                out.append(_made(f"let {g} = {inv_key}, {g}(f({x})) == {x}",
                                 name="roundtrips_with", source="mathema",
                                 route="best"))
            except Exception:
                pass

    scalar_ish = {"scalar", "int", "unknown"}
    if (facts.params and facts.param_kinds.get(facts.params[0]) in SEQUENCE_KINDS
            and all(facts.param_kinds.get(p) in scalar_ish for p in facts.params[1:])
            and numeric_return):
        xs = facts.params[0]
        # the transforms move the sequence in the first positional slot,
        # the other operands passed as they are
        transforms = operands[:1] == [xs]
        rest = operands[1:]
        rest_str = (", " + ", ".join(rest)) if rest else ""
        same = f"f({', '.join(operands)})"

        out.append(_made(f"min({xs}) <= {call}", name="bounded_lower",
                         source="mathema", route="best"))
        out.append(_made(f"{call} <= max({xs})", name="bounded_upper",
                         source="mathema", route="best"))

        if transforms:
            # a fixed reversal, not a random shuffle: necessary but not
            # sufficient for true permutation-invariance (invariant under
            # every permutation implies invariant under reversal, not the
            # converse), traded for a pure, stateless, by-name-referenceable
            # transform.
            out.append(_made(f"{same} == f(g({xs}){rest_str})", name="permutation_invariant",
                             source="mathema", route="probe",
                             funcs={"g": "mathema.f.reverse_seq"}))

            aux = "c" if "c" not in facts.params else "aux_c"
            # route best: the derive route composes these elementwise
            # transforms through a recognized fold's closed form, so a
            # linear fold's equivariance is proven rather than sampled. A
            # declared entry domain restricts the factor, or binds the
            # entries with the shift, so every transformed entry stays in it
            # entries declared as a union of intervals are bound to its
            # widest piece, so a scaled or shifted entry stays in that piece
            piece = _widest_piece(fn, xs) or _open_entries(fn, xs)
            entry_bounds = piece[:2] if piece is not None else declared.get(xs)
            # an entry domain open at an end keeps the factor and the shift
            # off their own ends, so no moved entry lands on the open end
            open_end = piece is not None and not (piece[2] and piece[3])
            factor = _scale_factor_range((-5.0, 5.0), [entry_bounds])
            if factor is not None:
                within = (f"for {xs} in {_interval_words(piece)}^n, "
                          if piece is not None else "")
                factor_words = _interval_words(
                    (*factor, not open_end, not open_end))
                out.append(_made(f"{within}let {aux} be "
                                 f"{factor_words}, "
                                 f"{aux}*{same} == f(g({xs}, {aux}){rest_str})",
                                 name="scale_equivariant", source="mathema",
                                 route="best", funcs={"g": "mathema.f.scale_seq"}))
            shift = _shift_binding((-5.0, 5.0), entry_bounds)
            if shift is not None:
                entries, offsets = shift
                bind = (f"for {xs} in {_interval_words(entries)}^n, "
                        if entries is not None else "")
                offset_words = _interval_words(
                    (*offsets, not open_end, not open_end))
                out.append(_made(f"{bind}let {aux} be {offset_words}, "
                                 f"{same} + {aux} == f(g({xs}, {aux}){rest_str})",
                                 name="translation_equivariant", source="mathema",
                                 route="best", funcs={"g": "mathema.f.shift_seq"}))

            if _sum_like_fold(fn, facts) is not None:
                # a plain accumulation treats every element alike, so the
                # order-insensitive family applies and, being a linear
                # fold, mostly proves
                out.append(_made(
                    f"f(g({xs}, {xs}){rest_str}) == {same} + {same}",
                    name="self_concat_additive", source="mathema",
                    route="best", funcs={"g": "mathema.f.concat_seq"}))
                out.append(_made(
                    f"f(g({xs}){rest_str}) == {same}",
                    name="order_invariant", source="mathema", route="best",
                    funcs={"g": "mathema.f.sort_seq"}))
                if len(facts.params) == 1 and _resolvable("numpy.sum"):
                    # the call form, not `=:=`: numpy.sum's own signature
                    # carries seven optional parameters, so positional
                    # equivalence is not meaningful, but the one-argument
                    # call is
                    out.append(_made(
                        f"{call} == g({xs})", name="sum_like",
                        source="mathema", route="best",
                        funcs={"g": "numpy.sum"}))

    # Output-contract invariants for a SEQUENCE-returning function whose
    # first argument is also a sequence: length, permutation, and type
    # preservation, the property-based-testing "some things never change"
    # invariants the shape battery never proposes. All three are probe-
    # only (dim/sorted/type have no symbolic form).
    if (facts.params and facts.returns_kind == "sequence"
            and facts.param_kinds.get(facts.params[0]) in SEQUENCE_KINDS):
        seq = facts.params[0]
        out.append(_made(f"len({call}) == len({seq})",
                         name="preserves_length", source="mathema",
                         route="probe"))
        out.append(_made(f"sorted({call}) == sorted({seq})",
                         name="is_permutation_of_input", source="mathema",
                         route="probe"))
        out.append(_made(f"type({call}) == type({seq})",
                         name="preserves_type", source="mathema",
                         route="probe"))
        out.append(_made(f"is_sorted_output({call})",
                         name="is_sorted_output", source="mathema",
                         route="probe"))

    # output_never_none: only where the body actually has a path that
    # returns None (a bare `return` or `return None`), so it is a real
    # risk worth pinning, not noise on every function.
    if any(isinstance(n, ast.Return)
           and (n.value is None
                or (isinstance(n.value, ast.Constant) and n.value.value is None))
           for n in ast.walk(facts.tree)):
        out.append(_made(f"output_never_none({call})",
                         name="output_never_none", source="mathema",
                         route="probe"))

    guard_types = _raise_guard_types(facts.tree, facts.params)
    for p, exc_name in guard_types.items():
        binding = _raising_binding(fn, facts, p, exc_name)
        if binding is None:
            continue
        out.append(_made(f"{binding}raises({call}, {exc_name})",
                         name=f"raises[{p}]", source="mathema", route="best"))

    premises, blocked = _guard_premises(fn, facts, cut)
    if cut or premises or blocked:
        out = [kept for kept in (
            _bound_to_cut(cj, made.get(cj.name), cut, premises, blocked)
            for cj in out) if kept is not None]
    if write:
        _write_suggested_claims(fn, out, key=key, root=root)
    return out


#: suggestions about the raising region itself, or decided from the
#: source, which a guard cut does not bind
_UNCUT = ("raises[", "is_defined", "is_deterministic", "is_state_safe",
          "is_reproducible", "excluded_outside_domain", "is_missing_safe",
          "is_empty_safe", "is_absent_safe")


def _whole(found):
    import sympy
    return sympy.S.Reals if found is None else found


def _as_set(bounds):
    """A declared `(lo, hi)` as a closed sympy interval."""
    import sympy
    lo, hi = bounds
    return sympy.Interval(-sympy.oo if math.isinf(lo) and lo < 0
                          else sympy.nsimplify(lo),
                          sympy.oo if math.isinf(hi) and hi > 0
                          else sympy.nsimplify(hi))


def _pieces(found) -> list:
    """The intervals of positive width a sympy set is made of; isolated
    points are left out."""
    import sympy
    parts = list(found.args) if isinstance(found, sympy.Union) else [found]
    return [part for part in parts if isinstance(part, sympy.Interval)
            and part.measure > 0]


def _end_words(value) -> str:
    return _num_words(value)


def _set_words(found) -> "str | None":
    """A sympy set of intervals in claim grammar (`(0, oo)`, `[-1, 0) ∪
    (0, 1]`), or None when it holds no interval of positive width."""
    if found is None:
        return None
    parts = _pieces(found)
    if not parts:
        return None
    return " ∪ ".join(
        ("(" if part.left_open or part.start.is_infinite else "[")
        + f"{_inward_words(part.start, True)}, "
        + f"{_inward_words(part.end, False)}"
        + (")" if part.right_open or part.end.is_infinite else "]")
        for part in parts)


def _inward_words(value, lower: bool) -> str:
    """An interval end as written: a number a float spells exactly (a
    decimal the guard was written with) as that float, any other (an
    irrational root, a third) as the nearest float on the inside, so
    the binding never reaches past the guard."""
    import sympy
    if value.is_infinite:
        return _end_words(value)
    number = float(value)
    rational = value.is_Rational and all(
        prime in (2, 5) for prime in sympy.factorint(value.q))
    if not rational:
        exact = sympy.nsimplify(number, rational=True)
        if lower and exact < value:
            number = math.nextafter(number, math.inf)
        elif not lower and exact > value:
            number = math.nextafter(number, -math.inf)
    return _num_words(number)


def _single_interval(found) -> "tuple | None":
    parts = _pieces(found)
    if len(parts) != 1:
        return None
    return (float(parts[0].start), float(parts[0].end))


def _mirrored_set(found):
    """The part of a set its own mirror image keeps: x with -x in it."""
    import sympy
    mirror = sympy.Union(*[sympy.Interval(-part.end, -part.start,
                                          part.right_open, part.left_open)
                           for part in _pieces(found)]) \
        if _pieces(found) else sympy.S.EmptySet
    return found & mirror


def _guard_cut_domains(fn, facts, declared: dict) -> dict:
    """Intent:
        `{param: sympy set}`: the working domain of every real scalar
        parameter that a raise guard of the function reads alone, or
        whose declared domain is open at an end or made of several
        pieces: the declared domain (the reals when none) minus every
        such guard's region, endpoints and openness as written. Other
        parameters are absent; `_guard_premises` covers guards that read
        several parameters.
    Raises:
        Nothing: a guard sympy cannot read is left to `_guard_premises`,
        which reports the parameter as not representable.
    """
    import sympy
    from .conjecture import _guard_interval, _real_set
    from .types import domain_from_signature
    try:
        bounds = domain_from_signature(fn)
    except Exception:
        bounds = {}
    out: dict = {}
    for p in facts.params:
        if facts.param_kinds.get(p) != "scalar":
            continue
        base = _real_set(bounds.get(p)) if p in bounds else sympy.S.Reals
        if base is None:
            continue
        raising = _single_guard_region(fn, facts, p)
        single = _guard_interval(bounds.get(p)) if p in bounds else None
        plain = single is not None and single[2] and single[3]
        if raising is sympy.S.EmptySet and (p not in bounds or plain):
            continue
        out[p] = base - raising
    return out


def _lifted_guards(fn, facts) -> "list | None":
    """The raise guards the piecewise lift reads from the function's
    own conditional raises, [] when it has none, None when it has
    some the lift cannot read."""
    if not facts.branch_count:
        return []
    if facts.loops or facts.recursion:
        return None
    try:
        from .symbolic._conditioned import lift_piecewise
        lifted = lift_piecewise(fn, facts)
    except Exception:
        return None
    if lifted is None:
        return None if _raise_guard_types(facts.tree, facts.params) else []
    return list(getattr(lifted, "raise_guards", ()) or ())


def _guard_region(cond):
    """The set of reals where a one-variable guard holds, or None when
    sympy cannot read it as a set within the fast cap."""
    import sympy
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    (sym,) = cond.free_symbols
    real = sympy.Symbol(str(sym), real=True)
    try:
        region = _with_timeout(lambda c=cond.subs(sym, real): c.as_set(),
                               FAST_TIMEOUT_SECONDS)
    except Exception:
        return None
    if region is sympy.S.EmptySet or isinstance(
            region, (sympy.Interval, sympy.Union, sympy.FiniteSet)):
        return region
    return None


def _single_guard_region(fn, facts, p: str):
    """Where the guards that read parameter `p` alone raise."""
    import sympy
    raising = sympy.S.EmptySet
    for cond, _exc in _lifted_guards(fn, facts) or ():
        if cond is sympy.false or not hasattr(cond, "free_symbols"):
            continue
        if {str(sym) for sym in cond.free_symbols} != {p}:
            continue
        region = _guard_region(cond)
        if region is not None:
            raising = raising | region
    return raising


def _region_words(found) -> "str | None":
    """A sympy set of reals in claim grammar, intervals of positive
    width and finite sets of points alike (`(-oo, 0) ∪ (1, oo)`,
    `{0}`), or None when it is empty or holds a point no float spells
    exactly."""
    import sympy
    parts = list(found.args) if isinstance(found, sympy.Union) else [found]
    words = []
    for part in parts:
        if isinstance(part, sympy.Interval) and part.measure > 0:
            words.append(_set_words(part))
        elif isinstance(part, sympy.FiniteSet) and all(
                value.is_Rational and all(prime in (2, 5) for prime in
                                          sympy.factorint(value.q))
                for value in part.args):
            words.append("{" + ", ".join(
                _num_words(value) for value in sorted(part.args)) + "}")
        else:
            return None
    return " ∪ ".join(words) or None


def _guard_box(cond) -> "tuple[dict, list] | None":
    """Intent:
        One raise guard's path condition as `({param: sympy set},
        [premise text])`: the region of each conjunct that reads one
        parameter, and each plain relation on several parameters as the
        claim-grammar text an `assuming` premise states. None for any
        other shape.
    """
    import sympy
    from .symbolic._base import REL_TEXT
    if len(cond.free_symbols) == 1:
        parts = [cond]
    else:
        parts = list(cond.args) if isinstance(cond, sympy.And) else [cond]
    regions: dict = {}
    texts: list = []
    for part in parts:
        names = {str(sym) for sym in part.free_symbols}
        if len(names) == 1:
            region = _guard_region(part)
            if region is None:
                return None
            (name,) = names
            regions[name] = regions.get(name, sympy.S.Reals) & region
        elif type(part) in REL_TEXT:
            texts.append(f"{part.lhs} {REL_TEXT[type(part)]} {part.rhs}")
        else:
            return None
    return regions, texts


def _raising_binding(fn, facts, p: str, exc_name: str) -> "str | None":
    """Intent:
        The prefix (`for x in (-oo, 0), `, `assuming x > y, `) that
        binds the raises(f(...), exc_name) suggestion on parameter `p`
        to where a guard reading `p` raises exc_name: the union of the
        guards that read `p` alone (each disjunct of an `or` guard is a
        guard of its own, since it raises whatever the other disjuncts
        hold), else the first guard on several
        parameters, each parameter bound to its region within the
        declared domain and each relation on several parameters stated
        as a premise. None when no such region can be stated.
    """
    import sympy
    if facts.param_kinds.get(p) == "string":
        return _string_raising_binding(facts.tree, p, exc_name)
    if facts.param_kinds.get(p) not in ("scalar", "int", "unknown"):
        return None
    boxes = []
    for cond, name in _lifted_guards(fn, facts) or ():
        if name != exc_name or cond is sympy.false or \
                not hasattr(cond, "free_symbols"):
            continue
        for part in (cond.args if isinstance(cond, sympy.Or) else (cond,)):
            if p in {str(sym) for sym in part.free_symbols}:
                box = _guard_box(part)
                if box is not None:
                    boxes.append(box)
    alone = [found[p] for found, premise in boxes
             if set(found) == {p} and not premise]
    regions: dict
    texts: list
    if alone:
        regions, texts = {p: sympy.Union(*alone)}, []
    elif boxes:
        regions, texts = boxes[0]
    else:
        return None
    from .conjecture import _real_set
    from .types import domain_from_signature
    try:
        bounds = domain_from_signature(fn)
    except Exception:
        bounds = {}
    binds = []
    for q in facts.params:
        if q not in regions:
            continue
        base = _real_set(bounds.get(q)) if q in bounds else None
        words = _region_words(regions[q] if base is None
                              else regions[q] & base)
        if words is None:
            return None
        binds.append(f"{q} in {words}")
    return (f"for {', '.join(binds)}, " if binds else "") + (
        f"assuming {' and '.join(texts)}, " if texts else "")


def _string_words(values: list) -> str:
    import json
    return "{" + ", ".join(json.dumps(v, ensure_ascii=False)
                           for v in dict.fromkeys(values)) + "}"


def _string_raising_binding(fdef, p: str, exc_name: str) -> "str | None":
    """Intent:
        The prefix binding a raises(...) suggestion on string parameter
        `p` to where its guard raises exc_name, for a top-level guard
        that compares `p` alone with string constants (`p not in {"a",
        "b"}`, `p == "a"`): the listed strings, or every string but
        them (`L[unicode] \\ {"a", "b"}`) when that language is
        installed. None for any other guard, or when an earlier
        statement may raise first.
    """
    for stmt in fdef.body:
        if isinstance(stmt, ast.If) and stmt.body and \
                isinstance(stmt.body[0], ast.Raise):
            raised = _raised_name(stmt.body[0])
            listed = _string_test(stmt.test, p)
            if listed is not None and raised == exc_name:
                values, inside = listed
                if inside:
                    return f"for {p} in {_string_words(values)}, "
                from .languages import resolves
                if not resolves("unicode"):
                    return None
                return f"for {p} in L[unicode] \\ {_string_words(values)}, "
        if any(isinstance(node, ast.Raise) for node in ast.walk(stmt)):
            return None
    return None


def _raised_name(stmt) -> "str | None":
    exc = stmt.exc
    if isinstance(exc, ast.Call):
        exc = exc.func
    return exc.id if isinstance(exc, ast.Name) else None


def _string_test(test, p: str) -> "tuple[list, bool] | None":
    """`(strings, inside)` for a test of `p` against string constants:
    the strings it names, and whether the test holds for exactly them
    (True) or for every other string (False)."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.left, ast.Name) and test.left.id == p):
        return None
    op, other = test.ops[0], test.comparators[0]
    if isinstance(op, (ast.In, ast.NotIn)) and isinstance(
            other, (ast.Set, ast.Tuple, ast.List)):
        items = other.elts
    elif isinstance(op, (ast.Eq, ast.NotEq)):
        items = [other]
    else:
        return None
    if not items or not all(isinstance(item, ast.Constant)
                            and isinstance(item.value, str) for item in items):
        return None
    return [item.value for item in items], isinstance(op, (ast.In, ast.Eq))


def _guard_premises(fn, facts, cut: dict) -> "tuple[list, set]":
    """Intent:
        `(premises, blocked)`: for each raise guard that reads several
        parameters, the claim-grammar texts of its negation, as
        `(parameters, texts)`, the joint working domain an `assuming`
        premise states; and the parameters whose guards cannot be
        stated so (a guard the lift cannot read, one sympy cannot set,
        a path guard whose negation is not a conjunction), over which
        no suggestion is made.
    """
    import sympy
    from .conjecture import _negated_guard_texts
    from .symbolic._base import NEGATED_REL, REL_TEXT
    guarded = set(_raise_guard_types(facts.tree, facts.params)) & \
        _value_guarded(facts.tree, facts.params)
    lifted = _lifted_guards(fn, facts)
    if lifted is None:
        return [], {p for p in guarded}
    premises: list = []
    blocked: set = set()
    read: set = set()
    for cond, _exc in lifted:
        if cond is sympy.false or not hasattr(cond, "free_symbols"):
            continue
        names = {str(sym) for sym in cond.free_symbols}
        if len(names) == 1:
            if _guard_region(cond) is None:
                blocked |= names
            read |= names
            continue
        if isinstance(cond, sympy.And):
            # a path guard: drop the conditions the parameters' own
            # working domains already settle
            rest = []
            for arg in cond.args:
                own = {str(sym) for sym in arg.free_symbols}
                if len(own) == 1:
                    (q,) = own
                    region = _guard_region(arg)
                    if q in cut and region is not None and \
                            cut[q].is_subset(region) is True:
                        continue
                rest.append(arg)
            cond = rest[0] if len(rest) == 1 else sympy.And(*rest)
        texts = (_negated_guard_texts(cond, NEGATED_REL, REL_TEXT)
                 if not isinstance(cond, sympy.And) else [])
        if texts:
            premises.append((names, texts))
        else:
            blocked |= names
        read |= names
    blocked |= guarded - read - set(cut)
    return premises, blocked


#: suggestions that call f at a transformed argument (a mirror, a swap,
#: its own output, a scaled or shifted value), which a guard on several
#: parameters can refuse whatever the premise
_TRANSFORMS = ("even", "odd", "idempotent", "commutative", "associative",
               "scale_equivariant", "translation_equivariant",
               "permutation_invariant", "self_concat_additive",
               "order_invariant")


def _bound_to_cut(cj, source, cut: dict, premises: list = (),
                  blocked: set = frozenset()):
    """A suggestion with every parameter a guard cuts bound to what the
    guard leaves, and every guard on several parameters it touches
    stated as an `assuming` premise; None when it would cross a guard
    that cannot be stated. A suggestion about the raising region itself
    is left as it is."""
    if source is None or cj.name.startswith(_UNCUT):
        return cj
    text, kw = source

    def mentions(p: str) -> bool:
        # every suggestion here calls f with all its parameters, a family
        # predicate on one parameter included
        return True
    if any(mentions(p) for p in blocked):
        return None
    assumed = [t for params, texts in premises
               if any(mentions(p) for p in params) for t in texts]
    if assumed and cj.name.split("[", 1)[0] in _TRANSFORMS:
        return None
    bound = set((getattr(cj, "domain", None) or {}).keys())
    binds = []
    for p, found in cut.items():
        if p in bound or not mentions(p):
            continue
        words = _set_words(found)
        if words is None:
            return None
        binds.append(f"{p} in {words}")
    if not binds and not assumed:
        return cj
    prefix = (f"for {', '.join(binds)}, " if binds else "") + (
        f"assuming {' and '.join(assumed)}, " if assumed else "")
    try:
        return claim(prefix + text, **kw)
    except Exception:
        return None


def _write_suggested_claims(fn, suggestions: list, key: str | None, root: str) -> str:
    """Intent:
        Append suggested claims to <root>/claims/<key>.claims.yaml, the
        declared layer load_declared() actually scans.

    Notes:
        Merges by claim name via spec.merge_entries. An existing claim
        at that name wins; a suggestion never clobbers an already-
        declared claim. key defaults the same way write_spec()'s own key
        does.
    """
    if key is None:
        from .authoring import _fn_key
        key = _fn_key(fn)
    path = os.path.join(root, "claims", f"{key}.claims.yaml")
    existing: dict = {}
    if os.path.exists(path):
        import yaml
        existing = yaml.safe_load(open(path)) or {}
    new_entry = {"claims": [declare(cj) for cj in suggestions]}
    merged_entry = merge_entries(existing.get(key, {}), new_entry)
    existing[key] = merged_entry
    return write_yaml(path, existing)


#: the families examine decides, and the effects that keep each from proven
_EXAMINED = {
    "is_state_safe": (("writes", "a write"),),
    "is_deterministic": (("hidden_reads", "a hidden read"),),
    "is_reproducible": (("hidden_reads", "a hidden read"),),
}
#: what leaves each examined family unknown
_UNREAD = {
    "is_state_safe": ("unknowns", "unknown_writes"),
    "is_deterministic": ("unknowns", "order_sensitive"),
    "is_reproducible": ("unknowns", "order_sensitive"),
}


def suggestion_sections(fn, suggestions: list, facts=None) -> list:
    """Intent:
        `(section, reason)` per suggestion, in order: `"unknowable"`
        with a one-line reason for a state or repeatability family the
        examination cannot read far enough to decide; `"question"` for
        a candidate answer to a question other suggestions answer too
        (monotonicity, shape, symmetry); `"individual"` for the rest.
        An examined family whose site the examination already sees is
        individual, its reason naming the site: adopting it records the
        falsification. The reason is `""` everywhere else.
    """
    from ._examine import examine
    from .claim_families import _generator_parameter
    from .families import aspect_label
    if facts is None:
        try:
            facts = effective_facts(fn)
        except Exception:
            facts = None
    effects: dict = {}
    out = []
    for cj in suggestions:
        if cj.name in _EXAMINED:
            generator = (_generator_parameter(fn, facts)
                         if cj.name != "is_deterministic"
                         and facts is not None else None)
            if generator not in effects:
                try:
                    effects[generator] = examine(fn, generator)
                except Exception:
                    effects[generator] = None
            found = effects[generator]
            if found is None:
                out.append(("unknowable", "the examination could not read "
                                          "the function"))
                continue
            seen = [(what, site) for kind, what in _EXAMINED[cj.name]
                    for site in getattr(found, kind)]
            if seen:
                what, site = seen[0]
                out.append(("individual", f"examine finds {what}: "
                                          f"{site.text}; adopting records it "
                                          f"as falsified"))
                continue
            unread = [site for kind in _UNREAD[cj.name]
                      for site in getattr(found, kind)]
            if unread:
                out.append(("unknowable", unread[0].text))
                continue
        out.append(("question" if aspect_label(cj.name) else "individual",
                    ""))
    return out


def gate_suggestions(fn) -> list:
    """`is_missing_safe(f)` and `is_absent_safe(f)` for a function with a
    parameter that admits the kind: the gates an author may assert,
    offered by `mathema claims --suggest` and never asserted by
    default."""
    from .conjecture import claim
    from .policy import _admits
    try:
        from . import analyze
        params = analyze(fn).params
    except Exception:
        return []
    out = []
    for kind, gate in (("missing", "is_missing_safe"), ("absent", "is_absent_safe")):
        if any(_admits(fn, p, kind) for p in params):
            out.append(claim(f"{gate}(f)", name=f"{gate}[f]", source="mathema",
                             route="examine"))
    return out


def _computes_a_number(fn, facts) -> bool:
    """Whether f computes a number from numbers, which is what accuracy
    (is_numerically_stable) asks about: a parameter of a numeric or
    container kind, and no return annotation naming anything but a
    number."""
    from .runtime_types import SEQUENCE_KINDS
    kinds = facts.param_kinds or {}
    if not any(kinds.get(p) in ("scalar", "int", "complex", *SEQUENCE_KINDS, "table")
               for p in facts.params):
        return False
    try:
        import inspect
        import typing
        declared = typing.get_type_hints(inspect.unwrap(fn)).get("return")
    except Exception:
        declared = None
    if declared is None:
        return True
    args = [a for a in typing.get_args(declared) if a is not type(None)] or [declared]
    numeric = (int, float, complex)
    try:
        import numpy as np
        numeric = (*numeric, np.number, np.ndarray)
    except ImportError:
        pass
    return all(isinstance(a, type) and issubclass(a, numeric) and not issubclass(a, bool)
               for a in args)


def _default_side_effects(fn) -> bool:
    """Whether examining fn finds a write a call with every defaulted
    parameter at its default can make (is_state_safe is offered only
    for a function without one)."""
    from ._examine import examine, reachable_at_defaults, writes_at_defaults
    try:
        found = examine(fn)
    except Exception:
        return False
    return bool(writes_at_defaults(fn, found)) or any(
        reachable_at_defaults(fn, found, site)
        for site in found.unknown_writes)
