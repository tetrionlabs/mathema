# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The base lifter (`lift()`) and the AST-to-sympy walking layer beneath
it, `_expr_to_sympy`/`_cond_to_sympy`/`_walk_lift_body`, local
symbolic arrays (`_SymbolicArray`), and callee inlining
(`_try_inline_callee`). `lift()` only ever accepts a loop-free,
branch-free, non-recursive, all-scalar body; `.conditioned`/`.fold`/
`.dot`/`.sum` each extend that for one specific, narrower shape, all
built on the same walker this module owns. See `mathema/symbolic/
__init__.py` for the package's own overview and public surface.
"""
from __future__ import annotations

from .._signatures import module_scope
import ast
import cmath
import contextlib
import contextvars
import inspect
import dataclasses
import types
from dataclasses import dataclass, field

import sympy

from .._math_vocab import (_BINOPS, _MATH_ATTRS, _SYMPY_FUNCS,
                           _call_name, _root_name)
from ..finite_sets import OpaqueRegistry, is_opaque_eligible
from ..runtime_types import SEQUENCE_KINDS
from .._signatures import callable_signature


# One canonical pair of tables for negating/rendering sympy
# relationals, previously duplicated in four modules, drifting apart
# was only a matter of time.
NEGATED_REL: dict = {}
REL_TEXT: dict = {}


def _init_rel_tables():
    NEGATED_REL.update({sympy.Lt: sympy.Ge, sympy.Le: sympy.Gt,
                        sympy.Eq: sympy.Ne, sympy.Gt: sympy.Le,
                        sympy.Ge: sympy.Lt, sympy.Ne: sympy.Eq})
    REL_TEXT.update({sympy.Ge: ">=", sympy.Gt: ">", sympy.Le: "<=",
                     sympy.Lt: "<", sympy.Ne: "!=", sympy.Eq: "=="})


_init_rel_tables()


class NotSymbolic(Exception):
    """A body or a law uses syntax this module doesn't lift to sympy.
    `category` tags *why*, from a fixed vocabulary (see
    reason_codes.Category), mathema audit --deriv-report's data source
    for turning a raw failure into an actionable suggestion (rewrite
    this construct vs. this is a mathema implementation limitation,
    not a bug in the target code), rather than pattern-matching the
    free-text message, which is for humans, not dispatch."""
    def __init__(self, message: str, category: str = "unsupported-syntax"):
        super().__init__(message)
        self.category = category


_SYMPY_RELOPS = {
    ast.Eq: sympy.Eq, ast.NotEq: sympy.Ne,
    ast.Lt: sympy.Lt, ast.LtE: sympy.Le,
    ast.Gt: sympy.Gt, ast.GtE: sympy.Ge,
}


#: elementary functions whose cmath and numpy forms compute on a complex
#: argument along the principal branch sympy reads them with
_PLANE_FUNCTIONS = frozenset({"sqrt", "exp", "log", "log10", "log2", "sin",
                              "cos", "tan", "sinh", "cosh", "tanh"})


def _complex_typed(value) -> bool:
    """Intent:
        Whether a lifted value stands for a Python complex number: it
        reads a parameter bound as a complex symbol, or the imaginary
        unit, anywhere outside an `Abs` (whose result is a real number).
        Python arithmetic with a complex operand always returns a
        complex, so a value built from one keeps the type.
    """
    if isinstance(value, tuple):
        return any(_complex_typed(v) for v in value)
    if isinstance(value, _SymbolicArray):
        return _complex_typed(value.expr)
    if not isinstance(value, sympy.Basic):
        return False
    if isinstance(value, sympy.Abs):
        return False
    if value is sympy.I:
        return True
    if isinstance(value, sympy.Symbol):
        return bool(value.is_complex) and value.is_extended_real is not True
    return any(_complex_typed(a) for a in value.args)


def _callee_object(node: ast.Call, ctx: "_LiftCtx | None"):
    """The object a call's function expression names in the module the
    body is read in (`math.exp`, a name imported from cmath), or None
    when it does not resolve there."""
    import builtins
    f = node.func
    scope = ctx.globals_ns if ctx is not None else {}
    if isinstance(f, ast.Name):
        if f.id in scope:
            return scope[f.id]
        return getattr(builtins, f.id, None)
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        module = scope.get(f.value.id)
        return getattr(module, f.attr, None) if module is not None else None
    return None


def _accepts_complex(node: ast.Call, name: str, ctx: "_LiftCtx | None") -> bool:
    """Intent:
        Whether the function a call names computes on a Python complex
        argument, as the lifted sympy function does: the builtin `abs`,
        `numpy.abs` and `numpy.conjugate`, and the cmath and numpy forms
        of the elementary functions in `_PLANE_FUNCTIONS`. Every other
        function (`float`, `min`, `max`, `round`, anything in the math
        module, a floor or a two-argument arctangent) raises TypeError
        on a complex argument or orders it in a way sympy does not, so
        it does not.

    Notes:
        A callee that does not resolve in the module's namespace does
        not accept complex.
    """
    import builtins
    obj = _callee_object(node, ctx)
    if obj is None:
        return False
    if obj is builtins.abs:
        return True
    module = getattr(obj, "__module__", None) or ""
    root = module.split(".")[0]
    if root == "cmath":
        return name in _PLANE_FUNCTIONS
    if root == "numpy":
        return name in _PLANE_FUNCTIONS or name in ("abs", "conjugate")
    return False


def _refuse_real_only(node: ast.AST, category: str) -> "NotSymbolic":
    """The refusal for a real-only operation applied to a complex value,
    which raises TypeError in Python."""
    return NotSymbolic(f"a real-only operation on a complex value raises "
                       f"TypeError: {ast.unparse(node)!r}", category=category)


def _unsupported_call_message(node: ast.Call) -> str:
    """`unsupported call {full expression}` alone is ambiguous for a
    nested call like `_display(np.minimum(r, R_CLIP))`, np.minimum
    lifts fine, only the outer `_display` doesn't, but ast.unparse(node)
    shows the whole expression either way. Names which specific call
    site is actually unresolved (the outer function itself if it's not
    in _SYMPY_FUNCS, or the keyword-argument usage if it is) alongside
    the full expression, so the culprit doesn't have to be guessed at
    from a nested expression."""
    name = _call_name(node)
    full = ast.unparse(node)
    if name in _SYMPY_FUNCS:
        culprit = f"{name}(...) called with keyword arguments"
    else:
        culprit = ast.unparse(node.func)
    return f"unsupported call {full!r}, unresolved: {culprit!r}"


@dataclass(frozen=True)
class _LiftCtx:
    """Threaded through every internal lift helper (_expr_to_sympy,
    _cond_to_sympy, _walk_lift_body) so an otherwise-unsupported call can
    attempt callee inlining (_try_inline_callee) without every one of
    those helpers needing its own plumbing for it. `globals_ns` is
    whichever function's body is *currently* being walked; it changes
    when a callee's own body is lifted in turn, since a callee may live
    in a different module with different global names, so it can't be
    fixed once at the top of the walk. `depth` is the remaining callee-
    inlining budget (see lift()'s `max_callee_depth`); `seen` is the set
    of already-inlined callees' ids along this specific path, so mutual
    recursion through calls (A calls B calls A) is refused outright via
    membership, not just eventually via depth exhaustion. `domain` is
    the declared domain over *whichever function's own parameters are
    currently in scope*, rebuilt (not inherited) each time a callee's
    own body is walked in turn, same reasoning as `globals_ns`: a
    callee's parameters have their own names, so the caller's domain
    dict (keyed by the caller's own parameter names) isn't meaningful
    for it directly, see _derive_passthrough_domain, which is what
    actually rekeys it for a callee. Used only for callee-branch and
    ternary-condition resolution (_try_inline_callee, the IfExp case in
    _expr_to_sympy), never for the top-level function's own branch
    gate, which lift() still refuses outright regardless of `domain`.
    `unmodified` (see _unmodified_params) is, likewise, whichever
    function's own parameters are currently in scope and never
    reassigned anywhere in its body, only for these does `domain`
    still describe the parameter's value at a ternary condition reached
    partway through the body, same guard lift_conditioned() already
    applies before trusting a domain against an `if` statement."""
    globals_ns: dict
    depth: int
    seen: frozenset
    domain: dict
    unmodified: frozenset
    # the method context, when the function under lift is one: the name
    # of its self parameter and the enclosing class, so a sibling call
    # (`self.helper(x)`) resolves on the class namespace. None/None for
    # a plain function; every other field's reasoning is unchanged.
    self_param: "str | None" = None
    self_class: "type | None" = None


def _unmodified_params(tree: ast.FunctionDef, param_names: set) -> set:
    """Signature parameters never reassigned anywhere in the body,
    only for these does the declared domain still describe the
    parameter's value at a branch point. Conservative on purpose: any
    assignment to the name anywhere (even in a branch never taken for
    this domain) disqualifies it, rather than trying to prove the
    reassignment itself is unreachable. Populates `_LiftCtx.unmodified`,
    needed unconditionally by `lift()`/`_try_inline_callee` (this
    module), and separately consulted by `.conditioned`'s own branch-
    pruning code for the same reason; it has no dependency on branch-
    pruning machinery itself, just an AST walk, so it lives here with
    the dataclass field it populates rather than with a caller."""
    reassigned = set()

    def _root(t):
        while isinstance(t, (ast.Attribute, ast.Subscript)):
            t = t.value
        return t.id if isinstance(t, ast.Name) else None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                name = _root(t)
                if name is not None:
                    reassigned.add(name)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            name = _root(node.target)
            if name is not None:
                reassigned.add(name)
    return param_names - reassigned


def _ternary_truth(test: ast.AST, ctx) -> bool | None:
    """A ternary's condition decided by the declared domain alone, the
    way `_conditioned._branch_condition_truth` decides an `if`
    statement's: a bare boolean name over a discrete domain, or a
    comparison of an unmodified parameter with a literal (`side ==
    "buy"` with `side` over one member). None when the domain leaves
    it open, never a guess."""
    if isinstance(test, ast.Name):
        if test.id not in ctx.unmodified:
            return None
        return _bare_name_truth(test.id, ctx.domain)
    from ._conditioned import _branch_condition_truth
    try:
        return _branch_condition_truth(test, ctx.domain, set(ctx.unmodified), {}, {})
    except Exception:
        return None


def _bare_name_truth(name: str, domain: dict) -> bool | None:
    """A bare boolean-valued name's truth value, decided the same way
    _branch_condition_truth's own bare-name case decides an `if`
    *statement*'s condition, the ternary-expression counterpart,
    previously unsupported (`_cond_to_sympy` refused a bare-name
    condition outright, since an ordinary real-valued sympy Symbol
    isn't itself a sympy Boolean). Only a *discrete* domain (`frozenset`,
    see grammar.py's `_set_value`) whose every member shares the same
    truthiness resolves definitively; a numeric interval's bare
    truthiness isn't attempted (0 may or may not be excluded), same
    restriction, same reasoning. `None` (undecided) otherwise, never a
    guess. Callers must additionally confirm `name` is unmodified before
    trusting `domain` at all (see ctx.unmodified); this function only
    decides truthiness given a domain value, it doesn't know whether
    that domain still describes the name's current value."""
    dom = domain.get(name)
    if not isinstance(dom, frozenset):
        return None
    results = {bool(v) for v in dom}
    return results.pop() if len(results) == 1 else None


def _derive_passthrough_domain(node: ast.Call, callee_params: list, ctx: "_LiftCtx") -> dict:
    """Bare-parameter-passthrough domain derivation for a callee's own
    branch conditioning: only a call-site argument that's a literal,
    bare reference to one of the *caller's* own domain-bounded
    parameters (`helper(x)`, not `helper(x + 1)`) contributes, the
    callee's parameter then inherits exactly the same bound, since the
    value really is the same number, not a derived one. Any other
    argument shape (a literal, an arithmetic expression, a local not in
    `ctx.domain`) is skipped for that parameter rather than guessed at;
    lift_conditioned() then either still resolves the callee's branches
    without it, or correctly declines, the same as it already does for
    any other undecidable branch."""
    domain: dict = {}
    for callee_param, arg in zip(callee_params, node.args):
        if isinstance(arg, ast.Name) and arg.id in ctx.domain:
            domain[callee_param] = ctx.domain[arg.id]
    return domain


def _method_ctx_fields(fn, facts) -> tuple:
    """Intent:
        (self_param, self_class) for _LiftCtx when `fn` is a method
        whose first parameter is self/cls and whose enclosing class
        resolves; (None, None) otherwise.
    """
    if facts.params and facts.params[0] in ("self", "cls"):
        cls = _enclosing_class(fn)
        if cls is not None:
            return facts.params[0], cls
    return None, None


def _module_function(func: ast.Attribute, globals_ns: dict):
    """Intent:
        The function a call names through modules alone
        (`helpers.g`, `h.g` for an aliased import, `pkg.sub.g`): the
        name the chain starts from resolves in `globals_ns` to a
        module, each step after it but the last is a module, and the
        last is a plain Python function whose source lies outside the
        installed library paths. None for anything else (a method of
        an object a module holds, a class, a library function).
    """
    steps: list = []
    node: ast.AST = func
    while isinstance(node, ast.Attribute):
        steps.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    holder = globals_ns.get(node.id)
    for attr in reversed(steps):
        if not inspect.ismodule(holder):
            return None
        holder = getattr(holder, attr, None)
    if not inspect.isfunction(holder):
        return None
    import os

    from .._examine import _INSTALLED
    path = os.path.abspath(holder.__code__.co_filename)
    if any(path.startswith(p + os.sep) for p in _INSTALLED):
        return None
    return holder


def _try_inline_callee(node: ast.Call, env: dict, ctx: "_LiftCtx",
                       opaque: "OpaqueRegistry | None" = None):
    """Attempt to inline a call to a plain, bare-name function this one
    calls, by recursively lifting the callee itself (lift(), the same
    base lifter, one callee-inlining step further down, or, if that
    fails specifically because the callee has a branch,
    lift_conditioned() with a domain derived from this call site's own
    bare-parameter-passthrough arguments, the same two-stage pattern
    try_prove() already uses at the top level) and substituting its
    parameters with this call site's own argument expressions, the
    derive-route counterpart to docstring.docstring_sync()'s callee
    resolution, capped at the same kind of max_callee_depth. `opaque`,
    when given, is forwarded into the callee's own lift unchanged,
    an opaque value's meaning doesn't depend on which function produced
    it, unlike `globals_ns`/`domain`/`unmodified`, so the callee shares
    the caller's registry rather than getting a fresh one. Declines
    (returns None, never raises, the caller falls back to its own
    ordinary unsupported-call error) whenever the attempt wouldn't be
    honest: a method call (`obj.method(...)`; a bare `name(...)`, a
    call through modules to a project function (`_module_function`)
    and a sibling method through self are attempted), keyword arguments, the depth budget
    exhausted or the callee already on this path (seen), the name not
    resolving to a real Python function, the callee itself failing to
    lift (unconditionally, or under a derived domain), a callee whose
    conditioned lift only resolves to `raises` (not a substitutable
    value), a callee with a composite (dataclass/dict-expanded)
    parameter (call-site substitution for those isn't implemented), or
    a mismatched argument count."""
    if node.keywords or ctx.depth <= 0:
        return None
    self_call = None
    if isinstance(node.func, ast.Name):
        callee = ctx.globals_ns.get(node.func.id)
    elif (isinstance(node.func, ast.Attribute)
          and isinstance(node.func.value, ast.Name)
          and node.func.value.id == ctx.self_param
          and ctx.self_class is not None):
        # a sibling-method call through self: resolved on the
        # enclosing class's own namespace (staticmethods unwrapped,
        # the same rules audit's discovery applies). The callee's own
        # self expands to the SAME composite field symbols this
        # caller's self already bound, so name-keyed substitution
        # unifies the two self views with no extra plumbing.
        member = vars(ctx.self_class).get(node.func.attr)
        if isinstance(member, staticmethod):
            callee, self_call = member.__func__, "static"
        else:
            callee, self_call = member, "instance"
    elif isinstance(node.func, ast.Attribute):
        callee = _module_function(node.func, ctx.globals_ns)
    else:
        return None
    if callee is None or not inspect.isfunction(callee) or id(callee) in ctx.seen:
        return None

    from ..analysis import SourceUnavailable, effective_facts
    from ._conditioned import lift_conditioned

    try:
        callee_facts = effective_facts(callee)
    except SourceUnavailable:
        return None
    callee_unmodified = (frozenset(_unmodified_params(callee_facts.tree, set(callee_facts.params)))
                        if callee_facts.tree is not None else frozenset())
    # derived unconditionally, not just when the callee has its own
    # branch: even a branch-free callee may itself call a *further*
    # callee that needs this domain (mid(x) calling leaf(x), where only
    # leaf branches; mid's own ctx.domain must already carry x's
    # bound before mid's body is ever walked, or that inner call never
    # sees a domain to condition against at all).
    callee_domain = _derive_passthrough_domain(node, callee_facts.params, ctx) if ctx.domain else {}
    callee_sp, callee_sc = _method_ctx_fields(callee, callee_facts)
    callee_ctx = _LiftCtx(globals_ns=module_scope(callee),
                          depth=ctx.depth - 1, seen=ctx.seen | {id(callee)},
                          domain=callee_domain, unmodified=callee_unmodified,
                          self_param=callee_sp, self_class=callee_sc)
    lifted = lift(callee, callee_facts, _ctx=callee_ctx, _opaque=opaque)
    if lifted is None and callee_facts.branch_count and callee_domain:
        conditioned = lift_conditioned(callee, callee_facts, callee_domain,
                                       _ctx=callee_ctx, _opaque=opaque)
        if conditioned is not None and conditioned.kind == "value":
            lifted = conditioned
    if lifted is None or isinstance(lifted.expr, (tuple, _SymbolicArray)):
        return None
    sig_params = list(lifted.sig_params)
    if self_call == "instance":
        # the implicit self slot: dropped from the positional zip; its
        # expanded field symbols are shared with the caller by name
        if not sig_params or lifted.aggregate.get(sig_params[0]) is None \
                and sig_params[0] in ("self", "cls"):
            pass
        if sig_params and sig_params[0] in ("self", "cls"):
            sig_params = sig_params[1:]
    if len(node.args) != len(sig_params) \
            or any(lifted.aggregate.get(p) is not None for p in sig_params):
        return None

    args = [_expr_to_sympy(a, env, ctx, opaque) for a in node.args]
    if any(isinstance(a, (tuple, _SymbolicArray)) for a in args):
        return None
    if any(_complex_typed(a) and not _complex_typed(lifted.params[p])
           for p, a in zip(sig_params, args)):
        # the callee was read over a real parameter; a complex argument
        # may meet a real-only operation in its body
        return None
    subs = {lifted.params[p]: a for p, a in zip(sig_params, args)}
    return lifted.expr.subs(subs, simultaneous=True)


@dataclass
class DerivedClaim:
    """A claim derived *from* a lifted expression rather than stated by
    hand, `concept` names what it asserts (e.g. "monotonic"),
    `statement` the claim text, `sketch` the derivation. Matches the
    shape `Lifted.derived` and `spec.reasoning_chain()` expect for a
    "derivation" step; nothing currently constructs one (no automatic
    property-derivation pass exists yet), so `Lifted.derived` is always
    empty today."""
    concept: str
    statement: str
    condition: str | None = None
    sketch: str | None = None


@dataclass
class Lifted:
    """A function body lifted to a sympy expression: the symbolic form the
    derive route reasons over. `expr` is an ordinary sympy.Expr for a
    function with a single return value; for a function whose `return`
    statement is a tuple (`return x, y`), it's a plain Python tuple of
    sympy.Expr, one per element; there is no vector/matrix type here,
    just a fixed-length group of otherwise-independent scalar results.

    `params` maps every liftable *quantity* to its symbol, ordinarily
    one entry per signature parameter, but a parameter that bundles many
    scalars (a flat dataclass, or a dict accessed by literal string keys,
    see _bind_params) expands into several composite-keyed entries
    ("cfg.a", "cfg.b") instead of one. `sig_params`/`aggregate` are what
    let `f(...)` call substitution still work in terms of the *real*
    signature: `sig_params` is the actual positional parameter order,
    and `aggregate[p]` is the list of composite keys `p` expanded into
    (or `None` for an ordinary, single-symbol parameter). `opaque`, when
    this lift encountered any non-numeric value (a string, `None`, an
    Enum member, see finite_sets.py), is the registry those values
    were registered through, carried here so a claim's own law text
    can register its own literals into the *same* registry (`f(x) ==
    "positive"` needs `"positive"` to resolve to the identical symbol
    the body itself produced, not an unrelated fresh one)."""
    expr: "sympy.Expr | tuple"
    params: dict            # possibly composite-keyed name -> sympy.Symbol
    sig_params: list = field(default_factory=list)
    aggregate: dict = field(default_factory=dict)
    unicode: str = ""
    latex: str = ""
    derived: list = field(default_factory=list)
    opaque: "OpaqueRegistry | None" = None
    branch_complete: bool = False
    # True for a full piecewise lift: expr carries EVERY branch with
    # its own symbolic guard, so it is valid at any argument, and
    # domain assumptions must never bake into its symbols (an assumed
    # sign would collapse the other branches, which is exactly the
    # single-branch unsoundness the piecewise form exists to avoid);
    # the domain acts through bound_context and pins only.


def _dataclass_fields(fn, param: str) -> list[str] | None:
    """If `param` is annotated with a real @dataclass type in fn's own
    signature, and every one of that dataclass's own fields is itself
    scalar (int/float, or unannotated), return the field names in
    declaration order, lift() then binds one symbol per field instead
    of refusing the whole function just because a bundle-of-scalars
    parameter isn't a bare scalar itself. `None` if `param` isn't
    dataclass-typed, or any of its own fields isn't itself scalar (a
    nested dataclass or a sequence-typed field stays out of scope)."""
    import dataclasses

    try:
        sig = callable_signature(fn)
    except (TypeError, ValueError):
        return None
    p = sig.parameters.get(param)
    if p is None or not dataclasses.is_dataclass(p.annotation):
        return None
    return _dataclass_field_names(p.annotation)


def _dataclass_field_names(cls) -> "list[str] | None":
    """Intent:
        The numeric (int/float) field names of a dataclass, or None
        when any field falls outside that vocabulary, the shared
        filter behind both the annotated-parameter path and a method's
        enclosing-class expansion.
    """
    fields = []
    for f in dataclasses.fields(cls):
        t = f.type
        if isinstance(t, type) and t not in (int, float):
            return None
        if isinstance(t, str) and t.strip().lower() not in ("int", "float"):
            return None
        fields.append(f.name)
    return fields or None


def _dict_keys_used(tree: ast.FunctionDef, param: str) -> list[str]:
    """Literal string keys `param` is subscripted with anywhere in the
    body (`param["key"]`), discovered by scanning rather than
    requiring a declared type, since a plain `dict`-typed (or
    unannotated) parameter carries no static field list of its own the
    way a dataclass does. First-occurrence order, deduplicated."""
    keys: list[str] = []
    seen: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
                and node.value.id == param and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str) and node.slice.value not in seen:
            seen.add(node.slice.value)
            keys.append(node.slice.value)
    return keys


def _key_chain(node: ast.Subscript, param: str) -> "list[str] | None":
    """The literal-string key chain of a subscript rooted at `param`
    (`cfg["a"]["b"]` -> ["a", "b"]), or None when the chain has a
    non-string key or is not rooted at `param`."""
    keys: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Subscript):
        s = cur.slice
        if not (isinstance(s, ast.Constant) and isinstance(s.value, str)):
            return None
        keys.append(s.value)
        cur = cur.value
    if isinstance(cur, ast.Name) and cur.id == param:
        return list(reversed(keys))
    return None


def _dict_key_tree(tree: ast.FunctionDef, param: str) -> dict:
    """The NESTED structure of literal string keys `param` is
    subscripted with: `cfg["a"]["b"]` -> {"a": {"b": {}}},
    `cfg["c"]` -> {"c": {}}. An empty dict at a key marks a leaf (a
    scalar value); a non-empty one, a nested dict. Lets a probe
    synthesise a dict whose deep keys are dicts too, so `cfg["a"]["b"]`
    does not subscript a scalar."""
    root: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            chain = _key_chain(node, param)
            if chain:
                cur = root
                for k in chain:
                    cur = cur.setdefault(k, {})
    return root


def _chain(node: ast.AST) -> "tuple[str, str] | None":
    """`(root, path)` for a read through fields and literal indices off
    a name, `o.address.zip` -> `("o", "address.zip")`,
    `o["lines"][0].qty` -> `("o", "lines[0].qty")`, else None."""
    steps: list = []
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        if isinstance(cur, ast.Attribute):
            steps.append(f".{cur.attr}")
        elif isinstance(cur.slice, ast.Constant) and isinstance(cur.slice.value, str):
            steps.append(f".{cur.slice.value}")
        elif isinstance(cur.slice, ast.Constant) and isinstance(cur.slice.value, int) \
                and not isinstance(cur.slice.value, bool) and cur.slice.value >= 0:
            steps.append(f"[{cur.slice.value}]")
        else:
            return None
        cur = cur.value
    if not steps or not isinstance(cur, ast.Name):
        return None
    path = "".join(reversed(steps))
    if not path.startswith("."):
        return None
    return cur.id, path[1:]


def _field_of(node: ast.AST, param: str) -> "str | None":
    """The field path a node reads off `param`: `param.qty`,
    `param["qty"]`, `param.address.zip`, `param.lines[0].qty`, else
    None."""
    found = _chain(node)
    return found[1] if found is not None and found[0] == param else None


def field_reads(tree: ast.FunctionDef, param: str) -> "tuple[list[str], list[str]]":
    """Intent:
        `(plain, length_only)`: the fields `param` is read through
        (`param.qty` or `param["qty"]`) anywhere in the body, and the
        fields read only as `len(param.sku)` or `len(param["sku"])`,
        each in first-occurrence order. A field read both ways is
        plain. An attribute in call position (`param.method(...)`) is
        not a field read.
    """
    call_funcs = {id(node.func) for node in ast.walk(tree)
                  if isinstance(node, ast.Call)}
    in_len: set = set()
    length_fields: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1
                and not node.keywords):
            name = _field_of(node.args[0], param)
            if name is not None:
                in_len.add(id(node.args[0]))
                if name not in length_fields:
                    length_fields.append(name)
    inner = {id(node.value) for node in ast.walk(tree)
             if isinstance(node, (ast.Attribute, ast.Subscript))
             and id(node) not in call_funcs and _field_of(node, param) is not None}
    plain: list[str] = []
    for node in ast.walk(tree):
        name = _field_of(node, param)
        if (name is not None and id(node) not in in_len and id(node) not in inner
                and id(node) not in call_funcs and name not in plain):
            plain.append(name)
    return plain, [f for f in length_fields if f not in plain]


#: `{param: [composite keys]}` for the row-bound parameters of the
#: claim being lifted: each expands into exactly these keys (`p.qty`,
#: `p.sku.len`), whatever its class
ROW_FIELDS: "contextvars.ContextVar[dict]" = contextvars.ContextVar("row_fields", default={})


@contextlib.contextmanager
def row_fields(fields: dict):
    """Intent:
        Bind `ROW_FIELDS` for the lifts made inside the block.
    """
    token = ROW_FIELDS.set(dict(fields))
    try:
        yield
    finally:
        ROW_FIELDS.reset(token)


def _numeric_annotation(t) -> bool:
    """Whether a field annotation reads as a number: `int`, `float`,
    either under `Annotated[...]`, or their names as strings."""
    import typing
    if typing.get_origin(t) is typing.Annotated:
        t = typing.get_args(t)[0]
    if isinstance(t, str):
        return t.strip().lower() in ("int", "float")
    return t in (int, float)


def _read_field_keys(fn, param: str, tree) -> "list[str] | None":
    """Intent:
        The composite keys a dataclass parameter lifts into when its
        declared fields are not all numeric: one per field the body
        reads, each of which must be a numeric field, plus
        `<param>.<field>.len` for a field read only as
        `len(param.field)`. None when the body reads a non-numeric
        field any other way, or the parameter is not a dataclass.
    """
    import dataclasses
    import typing
    try:
        annotation = callable_signature(fn).parameters[param].annotation
    except (TypeError, ValueError, KeyError):
        return None
    if not dataclasses.is_dataclass(annotation):
        return None
    try:
        hints = typing.get_type_hints(annotation, include_extras=True)
    except Exception:
        hints = {f.name: f.type for f in dataclasses.fields(annotation)}
    declared = {f.name for f in dataclasses.fields(annotation)}
    plain, length_only = field_reads(tree, param)
    if not (plain or length_only) or not set(plain + length_only) <= declared:
        return None
    if any(not _numeric_annotation(hints.get(f)) for f in plain):
        return None
    return [f"{param}.{f}" for f in plain] + [f"{param}.{f}.len" for f in length_only]


def _attr_keys_used(tree: ast.FunctionDef, param: str) -> list[str]:
    """Attribute fields `param` is READ through anywhere in the body
    (`param.rate`), the attribute counterpart of `_dict_keys_used`,
    same reasoning: an unannotated object parameter (a method's `self`
    above all) carries no static field list, so the fields the body
    actually reads ARE its scalar surface. First-occurrence order,
    deduplicated. An attribute in call position (`param.method(...)`)
    is a sibling call, not a field, and is excluded here; an attribute
    that is written, subscripted, or chained deeper is not a plain
    scalar read and is excluded too (the stateful gate refuses such
    methods before this ever matters)."""
    call_funcs = {id(node.func) for node in ast.walk(tree)
                  if isinstance(node, ast.Call)}
    deeper = {id(node.value) for node in ast.walk(tree)
              if isinstance(node, (ast.Attribute, ast.Subscript))}
    keys: list[str] = []
    seen: set = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == param
                and isinstance(node.ctx, ast.Load)
                and id(node) not in call_funcs
                and id(node) not in deeper
                and node.attr not in seen):
            seen.add(node.attr)
            keys.append(node.attr)
    return keys


def _enclosing_class(fn):
    """Intent:
        The class a method is defined on, resolved through
        `fn.__qualname__` against the function's own globals (nested
        classes walked dotted-part by dotted-part); None for a plain
        function, a local class, or anything unresolvable.
    """
    qual = getattr(fn, "__qualname__", "") or ""
    if "." not in qual:
        return None
    parts = qual.split(".")[:-1]
    if "<locals>" in parts:
        return None
    obj = (module_scope(fn)).get(parts[0])
    for part in parts[1:]:
        obj = getattr(obj, part, None)
    return obj if inspect.isclass(obj) else None


def _bind_params(fn, facts) -> tuple[dict, dict]:
    """One sympy Symbol per liftable quantity, ordinarily one per
    signature parameter, but a parameter that's either a flat, all-
    scalar-field dataclass (_dataclass_fields) or accessed only via
    literal-string subscripting (_dict_keys_used, dict-style) expands
    into one symbol per field/key instead, composite-keyed
    "<param>.<name>". Returns `(params, aggregate)`: `params` is the
    full possibly-expanded symbol table; `aggregate[p]` is the list of
    composite keys `p` expanded into, or `None` for an ordinary scalar
    parameter, see Lifted's docstring for why callers need both."""
    params: dict = {}
    aggregate: dict = {}
    rows = ROW_FIELDS.get()
    for p in facts.params:
        if rows.get(p):
            for k in rows[p]:
                # a `len(p.field)` key is a length: a whole number, never negative
                params[k] = (sympy.Symbol(k, integer=True, nonnegative=True)
                             if k.endswith(".len") else sympy.Symbol(k, real=True))
            aggregate[p] = list(rows[p])
            continue
        fields = _dataclass_fields(fn, p)
        if fields is None and facts.tree is not None \
                and p == facts.params[0] and p in ("self", "cls"):
            # a method's self: the enclosing class stands in for the
            # missing annotation. A dataclass class gets the same
            # numeric-field vocabulary the annotated path uses (a read
            # outside it refuses the expansion); a plain simple class
            # expands by the fields the body actually reads, the
            # dict-param precedent exactly.
            cls = _enclosing_class(fn)
            read = _attr_keys_used(facts.tree, p)
            if cls is not None and dataclasses.is_dataclass(cls):
                declared = _dataclass_field_names(cls)
                fields = (read if declared is not None
                          and set(read) <= set(declared) else None)
            else:
                fields = read or None
        keys = ([f"{p}.{fld}" for fld in fields] if fields
               else [f"{p}.{k}" for k in _dict_keys_used(facts.tree, p)]
               if facts.tree is not None else [])
        if not keys and facts.tree is not None:
            keys = _read_field_keys(fn, p, facts.tree) or []
        elif fields and facts.tree is not None:
            # a declared field read only as `len(p.field)` is its length
            _, length_only = field_reads(facts.tree, p)
            keys += [f"{p}.{f}.len" for f in length_only if f in fields]
        if keys:
            for k in keys:
                # a `len(p.field)` key is a length: a whole number, never negative
                params[k] = (sympy.Symbol(k, integer=True, nonnegative=True)
                             if k.endswith(".len") else sympy.Symbol(k, real=True))
            aggregate[p] = keys
        else:
            # a complex-annotated parameter genuinely receives complex
            # values, so a real=True symbol would prove real-only facts
            # it doesn't have; every other scalar defaults to real.
            if facts.param_kinds.get(p) == "complex":
                params[p] = sympy.Symbol(p, complex=True)
            else:
                params[p] = sympy.Symbol(p, real=True)
            aggregate[p] = None
    return params, aggregate


def _literal_int_index(node: ast.AST) -> int | None:
    """A tuple-subscript index must be a literal int known at lift time
    (`pt[0]`, `pt[-1]`); anything computed is out of scope, since the
    lifter has no notion of a symbolic index into a fixed-length tuple."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, int) \
            and not isinstance(node.operand.value, bool):
        return -node.operand.value
    return None


def _exact_numeric_literal(value: int | float,
                           written: "str | None" = None
                           ) -> "sympy.Integer | sympy.Rational":
    """An int/float literal from claim text, converted without the
    binary floating-point rounding `sympy.Float`/plain `sympy.sympify`
    would introduce for a float. Python's own `str()` of a float is
    already the shortest decimal string that round-trips to it, so
    parsing that string as a `Rational` recovers the exact decimal
    value a literal like `0.05` denotes (exactly one twentieth) rather
    than IEEE-754's nearest representable neighbor of it, the two
    differ at the ~1e-17 relative level, invisible for a single
    comparison but capable of leaving a real identity's difference
    non-zero (`falsified`, not just imprecise) once raised to a
    symbolic power elsewhere in the same expression. A real literal
    past the float range (`1e309`, which Python reads as an infinity)
    is the number `written` spells, 10**309; with no written text it
    does not lift."""
    if isinstance(value, (float, complex)) and not cmath.isfinite(value):
        exact = None
        if isinstance(value, float) and written:
            try:
                exact = sympy.Rational(written.replace("_", ""))
            except (TypeError, ValueError):
                exact = None
        if exact is None:
            raise NotSymbolic(f"a literal with no finite value: {value!r}",
                              category="non-numeric-constant")
        return exact
    if isinstance(value, complex):
        real = sympy.Rational(str(value.real)) if value.real else sympy.Integer(0)
        return real + sympy.I * sympy.Rational(str(value.imag))
    if isinstance(value, float):
        return sympy.Rational(str(value))
    return sympy.sympify(value)


def _cond_to_sympy(node: ast.AST, env: dict, ctx: "_LiftCtx | None" = None,
                   opaque: "OpaqueRegistry | None" = None):
    """Convert a ternary expression's own condition (`x if <cond> else
    y`) to a sympy Boolean/Relational, a separate conversion from
    _expr_to_sympy's own job of converting *values*, since a condition
    needs sympy relational objects (Eq/Lt/And/...) rather than a plain
    numeric expression. Only and/or/not and a single comparison are
    recognized (the same condition vocabulary _branch_condition_truth
    understands for an `if` *statement*'s condition, though this is a
    structurally separate, domain-agnostic conversion; see
    _expr_to_sympy's IfExp case for why no domain is needed here at
    all). A bare boolean-valued name isn't supported: an ordinary
    real-valued sympy Symbol isn't itself a sympy Boolean, and there's
    no reliable way to treat one as such without already knowing it's
    boolean-typed. `ctx`, when given, lets a comparison side that's
    itself an otherwise-unsupported call attempt callee inlining, same
    as _expr_to_sympy's own Call case. `opaque`, when given, lets a
    comparison side that's a non-numeric literal (`scale == "info"`)
    resolve via the same opaque-value registry the rest of this lift
    uses, see finite_sets.py."""
    if isinstance(node, ast.BoolOp):
        parts = [_cond_to_sympy(v, env, ctx, opaque) for v in node.values]
        return sympy.And(*parts) if isinstance(node.op, ast.And) else sympy.Or(*parts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return sympy.Not(_cond_to_sympy(node.operand, env, ctx, opaque))
    if isinstance(node, ast.Compare):
        # a CHAINED comparison (`0 <= x <= 1`) is the conjunction of its
        # links, exactly as Python evaluates `(0 <= x) and (x <= 1)`;
        # ruff prefers the chain over the spelled-out `and`, so the lift
        # accepts it rather than forcing an un-chain that ruff would undo.
        operands = [node.left, *node.comparators]
        parts = []
        for i, op in enumerate(node.ops):
            relop = _SYMPY_RELOPS.get(type(op))
            if relop is None:
                raise NotSymbolic(f"unsupported comparison in condition: "
                                  f"{ast.unparse(node)!r}", category="ternary")
            left = _expr_to_sympy(operands[i], env, ctx, opaque)
            right = _expr_to_sympy(operands[i + 1], env, ctx, opaque)
            if (isinstance(left, (tuple, _SymbolicArray))
                    or isinstance(right, (tuple, _SymbolicArray))):
                raise NotSymbolic(f"cannot use a tuple or array value in a "
                                  f"condition: {ast.unparse(node)!r}",
                                  category="tuple-in-expression")
            if relop not in (sympy.Eq, sympy.Ne) and (
                    _complex_typed(left) or _complex_typed(right)):
                # complex numbers have no order: `<` raises TypeError
                raise _refuse_real_only(node, "ternary")
            parts.append(relop(left, right))
        return sympy.And(*parts) if len(parts) > 1 else parts[0]
    raise NotSymbolic(f"unsupported ternary condition {ast.unparse(node)!r}",
                      category="ternary")


@dataclass(frozen=True)
class _SymbolicArray:
    """A local array built from `np.linspace`/`np.arange` (see
    _lift_array_constructor): its i-th element has a known closed form
    in terms of its own `index` symbol, so no explicit Python loop is
    needed to reason about it, an already-mapped elementwise
    operation (`np.cos`, `+`, ...) applied to it just becomes that same
    operation applied to `expr`, propagated by the explicit checks in
    _expr_to_sympy's BinOp/UnaryOp/Call cases (never via Python's own
    operator-dunder fallback, see the derive-route docs for why).
    `index` is a `sympy.Dummy`, not a plain `Symbol`, so two
    independently built arrays are never accidentally treated as
    aligned just because a generic index name repeats, same
    reasoning as OpaqueRegistry's own choice (finite_sets.py)."""
    expr: sympy.Expr
    index: "sympy.Dummy"
    length: sympy.Expr


def _lift_array_constructor(name: str, node: ast.Call, env: dict,
                            ctx: "_LiftCtx", opaque: "OpaqueRegistry | None"):
    """`np.linspace(start, stop, num[, endpoint=...])`/`np.arange(start,
    stop[, step])` each build an array whose i-th element has a known
    closed form, not an elementwise numeric function the way
    `_SYMPY_FUNCS` entries are (there's no scalar input to map over),
    so this is checked before that table, not added to it. Only
    reachable when `ctx is not None` (see the ast.Call case below),
    lift_fold()/lift_dot()/lift_sum() call _expr_to_sympy without a
    ctx, a deliberate, pre-existing scope boundary this reuses rather
    than risking a _SymbolicArray leaking into their own loop-body/
    accumulator machinery, none of which knows about this type."""
    allowed_kw = {"endpoint"} if name == "linspace" else set()
    if any(kw.arg not in allowed_kw for kw in node.keywords):
        raise NotSymbolic(f"unsupported keyword argument in {ast.unparse(node)!r}",
                          category="unsupported-call")
    args = [_expr_to_sympy(a, env, ctx, opaque) for a in node.args]
    if any(isinstance(a, (tuple, _SymbolicArray)) for a in args):
        raise NotSymbolic(f"array-valued argument to {ast.unparse(node)!r} is "
                          "not supported", category="unsupported-call")
    index = sympy.Dummy("i", integer=True)
    if name == "linspace":
        if len(node.args) != 3:
            raise NotSymbolic(f"np.linspace(...) needs exactly (start, stop, "
                              f"num): {ast.unparse(node)!r}", category="unsupported-call")
        start, stop, num = args
        endpoint = True
        for kw in node.keywords:
            if not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool)):
                raise NotSymbolic(f"endpoint= must be a literal bool: "
                                  f"{ast.unparse(node)!r}", category="unsupported-call")
            endpoint = kw.value.value
        step = (stop - start) / (num - 1 if endpoint else num)
        length = num
    else:
        if len(node.args) not in (2, 3):
            raise NotSymbolic(f"np.arange(...) needs (start, stop) or (start, "
                              f"stop, step): {ast.unparse(node)!r}", category="unsupported-call")
        if len(node.args) == 2:
            start, stop = args
            step = sympy.Integer(1)
        else:
            start, stop, step = args
        length = sympy.ceiling((stop - start) / step)
    return _SymbolicArray(start + index * step, index, length)


def _array_elementwise_binop(op, left, right):
    """Propagate a BinOp through a _SymbolicArray operand explicitly,
    never via Python's operator-dunder fallback (see _expr_to_sympy's
    ast.BinOp case, and _SymbolicArray's own docstring for why).
    Array-with-array requires the *same* index Dummy (two independently
    built arrays are never assumed aligned, even if they happen to
    share a length); array-with-scalar broadcasts the scalar
    unchanged."""
    l_arr, r_arr = isinstance(left, _SymbolicArray), isinstance(right, _SymbolicArray)
    if l_arr and r_arr:
        if left.index != right.index:
            raise NotSymbolic(
                "combines two independently built arrays (different "
                "np.linspace/np.arange calls), only elementwise operations "
                "within the same array are supported", category="array-index-mismatch")
        return _SymbolicArray(op(left.expr, right.expr), left.index, left.length)
    if l_arr:
        return _SymbolicArray(op(left.expr, right), left.index, left.length)
    return _SymbolicArray(op(left, right.expr), right.index, right.length)


def _apply_elementwise(func, args):
    """Apply a _SYMPY_FUNCS entry across one or more _SymbolicArray args
    (`np.cos(phi)`, `np.minimum(phi, other)`, ...), propagating the
    shared index explicitly, same reasoning as
    _array_elementwise_binop."""
    arrays = [a for a in args if isinstance(a, _SymbolicArray)]
    index, length = arrays[0].index, arrays[0].length
    for a in arrays[1:]:
        if a.index != index:
            raise NotSymbolic(
                "combines two independently built arrays (different "
                "np.linspace/np.arange calls) in one call, only elementwise "
                "operations within the same array are supported",
                category="array-index-mismatch")
    plain_args = [a.expr if isinstance(a, _SymbolicArray) else a for a in args]
    return _SymbolicArray(func(*plain_args), index, length)


def _simplify_maybe_array(value):
    """sympy.simplify(), aware of _SymbolicArray, a bare _SymbolicArray
    (or one inside a tuple-return) isn't itself sympifiable, so
    simplification runs on its own `.expr` instead."""
    from .._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    try:
        if isinstance(value, _SymbolicArray):
            return _SymbolicArray(
                _with_timeout(lambda: sympy.simplify(value.expr),
                              FAST_TIMEOUT_SECONDS),
                value.index, value.length)
        return _with_timeout(lambda: sympy.simplify(value),
                             FAST_TIMEOUT_SECONDS)
    except Exception:
        # simplification is cosmetic; the unsimplified form is sound
        return value


def _display_value(value):
    """A renderable stand-in for sympy.pretty()/sympy.latex() output,
    _SymbolicArray isn't itself sympifiable, so its per-element formula
    (in terms of its own index symbol) stands in for the array as a
    whole; recurses into a tuple-return so a tuple containing an array
    element still renders."""
    if isinstance(value, _SymbolicArray):
        return value.expr
    if isinstance(value, tuple):
        return tuple(_display_value(v) for v in value)
    return value


def _expr_to_sympy(node: ast.AST, env: dict, ctx: "_LiftCtx | None" = None,
                   opaque: "OpaqueRegistry | None" = None):
    """Convert one real-source expression node to sympy, resolving names
    against `env` (params, plus prior local bindings during a body lift).
    Most nodes return a sympy.Expr; ast.Tuple returns a plain Python tuple
    of results instead (see Lifted's docstring), every other case
    explicitly refuses a tuple-valued operand rather than letting Python's
    own tuple arithmetic (`(a, b) + 1`, `-​(a, b)`) raise an opaque
    TypeError past this function's NotSymbolic boundary. `ctx`, when
    given (lift()/lift_conditioned()'s own body walk always supplies
    one; law/fold-update lifting elsewhere in this module still doesn't,
    leaving those call sites at their pre-existing behavior), lets an
    ast.Call this function can't otherwise resolve attempt callee
    inlining (_try_inline_callee) before giving up. `opaque`, when
    given, lets a non-numeric constant (a string, `None`, an Enum
    member) lift too, via finite_sets.py's registry, instead of always
    refusing outright, see OpaqueRegistry's own docstring for what's
    eligible and why. A constant-only *tuple* is deliberately NOT
    registered as a single opaque value here, even when `opaque` is
    given; `ast.Tuple` already has an established, tested meaning
    (multiple independent return values, see Lifted's own docstring),
    and conflating the two would silently change what `return a, b`
    means for any all-constant tuple. See the derive-route docs for
    this boundary."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, complex) and node.value.imag == 0:
            # a complex literal on the real axis is still a Python
            # complex, which the exact number it denotes does not show
            raise NotSymbolic(f"a complex literal with no imaginary part "
                              f"lifts to a real number: {ast.unparse(node)!r}")
        if not isinstance(node.value, bool) and isinstance(node.value, (int, float, complex)):
            return _exact_numeric_literal(
                node.value, getattr(node, "mathema_written", None))
        if opaque is not None and is_opaque_eligible(node.value):
            return opaque.register(node.value)
        raise NotSymbolic(f"non-numeric constant {node.value!r}",
                          category="non-numeric-constant")
    if isinstance(node, ast.Name):
        if isinstance(env.get(node.id), _LocalLambda):
            raise NotSymbolic(
                f"{node.id!r} is a lambda, not a value, call it",
                category="unsupported-lambda")
        if node.id in env:
            return env[node.id]
        raise NotSymbolic(f"unbound name {node.id!r}", category="unbound-name")
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        # a read through fields and literal indices bound as one
        # composite key (`o.address.zip`, `o.lines[0].qty`)
        chained = _chain(node)
        if chained is not None and f"{chained[0]}.{chained[1]}" in env:
            return env[f"{chained[0]}.{chained[1]}"]
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name):
            composite = f"{node.value.id}.{node.attr}"
            if composite in env:
                return env[composite]
        from ..analysis import _MATH_MODULES

        if _root_name(node.value) in _MATH_MODULES and node.attr in _MATH_ATTRS:
            return _MATH_ATTRS[node.attr]
        raise NotSymbolic(f"unsupported attribute {ast.unparse(node)!r}",
                          category="unsupported-attribute")
    if isinstance(node, ast.Tuple):
        return tuple(_expr_to_sympy(e, env, ctx, opaque) for e in node.elts)
    if isinstance(node, ast.Subscript):
        # a literal-string key on a bare parameter/local name is named-
        # dict-style field access (`params["a"]`, see _bind_params/
        # Lifted's docstring), checked before the tuple-index path,
        # since a string key can never be a valid tuple index anyway.
        if isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            composite = f"{node.value.id}.{node.slice.value}"
            if composite in env:
                return env[composite]
            raise NotSymbolic(f"unbound dict key {ast.unparse(node)!r}",
                              category="unbound-name")
        value = _expr_to_sympy(node.value, env, ctx, opaque)
        if isinstance(value, sympy.IndexedBase):
            # a sequence parameter bound to its own IndexedBase (see
            # lift_sum()), indexed by a *symbolic* expression, not
            # necessarily a literal, e.g. `a[i]` inside a loop over `i`.
            # Never reachable from lift()/lift_conditioned()/lift_fold()'s
            # own env construction, none of which ever bind a name to an
            # IndexedBase, only lift_sum() does, so this is additive,
            # not a behavior change for anything else.
            idx_val = _expr_to_sympy(node.slice, env, ctx, opaque)
            if isinstance(idx_val, tuple):
                raise NotSymbolic(f"cannot index {ast.unparse(node.value)!r} by a "
                                  f"tuple value: {ast.unparse(node)!r}",
                                  category="tuple-in-expression")
            return value[idx_val]
        if not isinstance(value, tuple):
            raise NotSymbolic(f"subscript on a non-tuple expression: {ast.unparse(node)!r}",
                              category="invalid-tuple-index")
        idx = _literal_int_index(node.slice)
        if idx is None or not (-len(value) <= idx < len(value)):
            raise NotSymbolic(f"tuple index out of range or not a literal "
                              f"int: {ast.unparse(node)!r}", category="invalid-tuple-index")
        return value[idx]
    if isinstance(node, ast.IfExp):
        # a bare boolean-valued name condition (`x if flag else y`) is
        # resolved directly against the domain when possible, the
        # ternary counterpart to _branch_condition_truth's own bare-name
        # case for an `if` *statement*'s condition, rather than always
        # falling through to the ordinary domain-agnostic Piecewise
        # path below. Only when `flag` is a genuine, never-reassigned
        # parameter of whichever function is currently being walked
        # (ctx.unmodified) and its declared domain pins it to exactly
        # one of {True, False} (never a numeric interval's bare
        # truthiness, same restriction _branch_condition_truth applies)
        #, otherwise falls through unchanged.
        if ctx is not None and ctx.domain:
            resolved = _ternary_truth(node.test, ctx)
            if resolved is not None:
                return _expr_to_sympy(node.body if resolved else node.orelse, env, ctx, opaque)
        # otherwise: a ternary lifts to a sympy Piecewise unconditionally,
        # no domain needed at lift time (Piecewise is domain-agnostic
        # by construction); try_prove's own refine()/_resolve_clamps()/
        # sign-decidability chain is what later collapses it to a
        # single branch once domain assumptions are actually known,
        # the same two-stage split lift()/try_prove() already use for
        # Min/Max clamps.
        cond = _cond_to_sympy(node.test, env, ctx, opaque)
        body_val = _expr_to_sympy(node.body, env, ctx, opaque)
        else_val = _expr_to_sympy(node.orelse, env, ctx, opaque)
        if isinstance(body_val, (tuple, _SymbolicArray)) or isinstance(else_val, (tuple, _SymbolicArray)):
            raise NotSymbolic(f"cannot use a tuple or array value in a ternary "
                              f"expression: {ast.unparse(node)!r}", category="tuple-in-expression")
        return sympy.Piecewise((body_val, cond), (else_val, True))
    if isinstance(node, (ast.Compare, ast.BoolOp)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
        # a truth-valued expression in VALUE position (`return mi <=
        # chance`, `(a < b) * x`): Python's bool is an int, so the
        # faithful lift is the 0/1 indicator of the condition, the
        # same Piecewise shape a ternary lowers to. Every numeric
        # mechanism downstream (proving, interval evaluation,
        # sampling) then handles it as the quantity it really is.
        cond = _cond_to_sympy(node, env, ctx, opaque)
        return sympy.Piecewise((sympy.Integer(1), cond),
                               (sympy.Integer(0), True))
    if isinstance(node, ast.UnaryOp):
        v = _expr_to_sympy(node.operand, env, ctx, opaque)
        if isinstance(v, tuple):
            raise NotSymbolic(f"cannot use a tuple value in a unary operation: "
                              f"{ast.unparse(node)!r}", category="tuple-in-expression")
        if isinstance(node.op, ast.USub):
            return _SymbolicArray(-v.expr, v.index, v.length) if isinstance(v, _SymbolicArray) else -v
        if isinstance(node.op, ast.UAdd):
            return v
        raise NotSymbolic(f"unsupported unary op in {ast.unparse(node)!r}")
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise NotSymbolic(f"unsupported operator in {ast.unparse(node)!r}")
        left = _expr_to_sympy(node.left, env, ctx, opaque)
        right = _expr_to_sympy(node.right, env, ctx, opaque)
        if isinstance(left, tuple) or isinstance(right, tuple):
            raise NotSymbolic(f"cannot use a tuple value in an arithmetic "
                              f"operation: {ast.unparse(node)!r}", category="tuple-in-expression")
        typed = _complex_typed(left) or _complex_typed(right)
        if typed and isinstance(node.op, (ast.Mod, ast.FloorDiv)):
            raise _refuse_real_only(node, "unsupported-syntax")
        if isinstance(left, _SymbolicArray) or isinstance(right, _SymbolicArray):
            result = _array_elementwise_binop(op, left, right)
        else:
            result = op(left, right)
        if typed and not _complex_typed(result):
            # `z - z` is the number 0 but the Python value 0j
            raise _refuse_real_only(node, "unsupported-syntax")
        return result
    if isinstance(node, ast.Call):
        if (isinstance(node.func, ast.Name) and node.func.id == "len"
                and len(node.args) == 1 and not node.keywords
                and isinstance(node.args[0], (ast.Attribute, ast.Subscript))):
            chained = _chain(node.args[0])
            composite = f"{chained[0]}.{chained[1]}.len" if chained is not None else None
            if composite is not None and composite in env:
                return env[composite]
        if (isinstance(node.func, ast.Name)
                and isinstance(env.get(node.func.id), _LocalLambda)
                and not node.keywords):
            lam = env[node.func.id]
            if len(node.args) != len(lam.params):
                raise NotSymbolic(
                    f"{node.func.id}() called with {len(node.args)} args, "
                    f"expected {len(lam.params)}",
                    category="unsupported-lambda")
            call_env = dict(env)
            for pname, arg in zip(lam.params, node.args):
                call_env[pname] = _expr_to_sympy(arg, env, ctx, opaque)
            return _expr_to_sympy(lam.body, call_env, ctx, opaque)
        name = _call_name(node)
        if ctx is not None and name in ("linspace", "arange"):
            return _lift_array_constructor(name, node, env, ctx, opaque)
        if name not in _SYMPY_FUNCS or node.keywords:
            if ctx is not None:
                inlined = _try_inline_callee(node, env, ctx, opaque)
                if inlined is not None:
                    return inlined
            raise NotSymbolic(_unsupported_call_message(node),
                              category="unsupported-call")
        args = [_expr_to_sympy(a, env, ctx, opaque) for a in node.args]
        if any(isinstance(a, tuple) for a in args):
            raise NotSymbolic(f"cannot pass a tuple value to a function call: "
                              f"{ast.unparse(node)!r}", category="tuple-in-expression")
        typed = any(_complex_typed(a) for a in args)
        if typed and not _accepts_complex(node, name, ctx):
            raise _refuse_real_only(node, "unsupported-call")
        if any(isinstance(a, _SymbolicArray) for a in args):
            result = _apply_elementwise(_SYMPY_FUNCS[name], args)
        else:
            result = _SYMPY_FUNCS[name](*args)
        if typed and name not in ("abs", "Abs") and not _complex_typed(result):
            # `cmath.exp(1j * math.pi)` is the number -1 but the Python
            # value (-1+1.2e-16j)
            raise _refuse_real_only(node, "unsupported-call")
        return result
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp,
                         ast.GeneratorExp)):
        raise NotSymbolic(
            f"a comprehension outside the recognized sum(...) shapes: "
            f"{ast.unparse(node)!r}, sum(<generator>) derives; a "
            f"comprehension whose value is a built list or dict is vector-valued "
            f"and out of scope",
            category="unsupported-comprehension")
    if isinstance(node, ast.Lambda):
        raise NotSymbolic(
            f"a lambda outside the recognized shapes: "
            f"{ast.unparse(node)!r}, assign it to a local and call "
            f"it, or bind it via funcs=",
            category="unsupported-lambda")
    raise NotSymbolic(f"unsupported syntax {ast.unparse(node)!r}")


def strip_docstring(body: list) -> list:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body



@dataclass
class _LocalLambda:
    """Intent:
        A body-local `g = lambda t: ...` held as a definition in the
        lifting environment: `params` the positional names, `body` the
        lambda's expression AST. Applied by substitution at each call
        site; a _LocalLambda escaping into value position (returned,
        used in arithmetic) is not a value and fails the lift there.
    """
    params: list
    body: object


def _walk_lift_body(body: list, env: dict, ctx: "_LiftCtx | None" = None,
                    allow_raise: bool = False, opaque: "OpaqueRegistry | None" = None):
    """Walk `body`, folding single-name assignments into `env` and
    stopping at the first Return (a value) or, only when `allow_raise`,
    lift_conditioned()'s own case, Raise (an exception). Both lift()
    and lift_conditioned() delegate here so their real behavior can't
    silently drift apart into two copies, and so a failure carries
    exactly *where* and *why* it happened rather than being collapsed
    into a bare None the moment it's caught. `ctx`, when given, is
    forwarded to every _expr_to_sympy call so a call this body makes to
    an unresolved function can attempt callee inlining. `opaque`,
    likewise, lets a non-numeric constant lift via finite_sets.py.

    Returns `(kind, value, failure)`: on success, `kind` is `"value"`
    (`value` the sympy expr or tuple of exprs) or `"raises"` (`value` the
    `raise` statement reached); on failure, `kind` is None and `failure` is
    `{"line", "statement", "message", "category"}`, `category` straight
    from the NotSymbolic that caused it (or a fixed "unsupported-
    statement"/"missing-return" for this function's own structural
    checks), never re-derived by matching the free-text message. This
    structured failure is what `inventory.derivability_report()`
    (`mathema audit --deriv-report`) uses to name the exact blocking
    construct and line for an underivable function, instead of only a
    generic "not liftable" summary."""
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name) \
                and isinstance(stmt.value, ast.Lambda):
            # a body-local lambda: held as a definition, applied at its
            # call sites by direct substitution (see _expr_to_sympy's
            # Call branch), never itself a value
            lam = stmt.value
            if (lam.args.posonlyargs or lam.args.kwonlyargs
                    or lam.args.vararg or lam.args.kwarg
                    or lam.args.defaults):
                return None, None, {
                    "line": stmt.lineno, "statement": ast.unparse(stmt),
                    "message": "a lambda with non-positional parameters "
                               "is not derivable",
                    "category": "unsupported-lambda"}
            env[stmt.targets[0].id] = _LocalLambda(
                [a.arg for a in lam.args.args], lam.body)
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            try:
                env[stmt.targets[0].id] = _expr_to_sympy(stmt.value, env, ctx, opaque)
            except NotSymbolic as e:
                return None, None, {"line": stmt.lineno, "statement": ast.unparse(stmt),
                                    "message": str(e), "category": e.category}
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            try:
                result = _expr_to_sympy(stmt.value, env, ctx, opaque)
            except NotSymbolic as e:
                return None, None, {"line": stmt.lineno, "statement": ast.unparse(stmt),
                                    "message": str(e), "category": e.category}
            return "value", result, None
        elif allow_raise and isinstance(stmt, ast.Raise):
            return "raises", stmt, None
        else:
            kind = type(stmt).__name__
            allowed = "a single-name assignment or a final return" + \
                     (" or raise" if allow_raise else "")
            return None, None, {"line": stmt.lineno, "statement": ast.unparse(stmt),
                                "message": f"a {kind} statement isn't liftable here "
                                          f"(only {allowed} is)",
                                "category": "unsupported-statement"}
    return None, None, {"line": body[-1].lineno if body else None, "statement": None,
                        "message": "function body has no return statement",
                        "category": "missing-return"}


def call_suspends(fn) -> "str | None":
    """Intent:
        What calling `fn` returns in place of running its body, read
        from its code flags: "a generator", "a coroutine" or "an async
        generator" (each an object the body runs in only when it is
        iterated or awaited); None for a function whose call runs its
        body.
    """
    code = getattr(fn, "__code__", None)
    flags = getattr(code, "co_flags", 0)
    if not isinstance(flags, int):
        return None
    if flags & inspect.CO_ASYNC_GENERATOR:
        return "an async generator"  # :draft
    if flags & (inspect.CO_COROUTINE | inspect.CO_ITERABLE_COROUTINE):
        return "a coroutine"
    if flags & inspect.CO_GENERATOR:
        return "a generator"
    return None


_CALL_KEYWORDS: "contextvars.ContextVar[frozenset | None]" = contextvars.ContextVar(
    "mathema_call_keywords", default=None)


#: how many positional arguments the call being read passes, None when unknown
_CALL_POSITIONAL: "contextvars.ContextVar[int | None]" = contextvars.ContextVar(
    "mathema_call_positional", default=None)


@contextlib.contextmanager
def call_keywords(call_src: "str | None"):  # :draft
    """Intent:
        While the block runs, the wrapper readings know which keywords the
        call `call_src` passes (`f(x, y=y)` passes `y`) and how many
        positional arguments, so a wrapper that keeps a keyword of its own
        is read for a call that does not pass it, and one that needs a
        first positional argument for a call that passes one. Nothing is
        known for None, for text that is not one call, and for a call that
        unpacks a mapping (`f(**k)`); the positional count is not known
        for a call with a starred argument.
    """
    known = None
    if call_src is not None:
        try:
            call = ast.parse(call_src, mode="eval").body
        except SyntaxError:
            call = None
        if isinstance(call, ast.Call) and all(k.arg is not None for k in call.keywords):
            known = frozenset(k.arg for k in call.keywords)
    positional = None
    if known is not None and not any(isinstance(a, ast.Starred) for a in call.args):
        positional = len(call.args)
    token, count = _CALL_KEYWORDS.set(known), _CALL_POSITIONAL.set(positional)
    try:
        yield
    finally:
        _CALL_KEYWORDS.reset(token)
        _CALL_POSITIONAL.reset(count)


def _wrapper_is_read(fn) -> bool:  # :draft
    """Intent:
        Whether `fn` is a wrapper whose call is read as calling the function it
        wraps and returning or raising what it does: the `functools.lru_cache`
        and `functools.cache` wrapper, a `staticmethod`, an instance whose
        `__call__` hands its arguments to the wrapped function unchanged
        (`hands_over_to_wrapped`), and a wrapper defined in mathema itself (its
        call adapters and its domain and dimension guards, which core reads on
        their own).
    """
    import functools
    import os
    import types
    if type(fn) is getattr(functools, "_lru_cache_wrapper", None) \
            or type(fn) is staticmethod:
        return True
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    if type(fn) is not types.FunctionType:
        from .._instance_callable import hands_over_to_wrapped
        return str(getattr(type(fn), "__module__", "")).split(".", 1)[0] == "mathema" \
            or hands_over_to_wrapped(fn)
    return os.path.abspath(fn.__code__.co_filename).startswith(package) \
        or _passes_through(fn) or _dispatches_to_wrapped(fn)  # :draft


def only_catches(fn):  # :draft
    """Intent:
        The function `fn` wraps, when `fn` is a wrapper that returns that
        function's own value wherever the function returns; None for
        anything else. The wrapper's definition is, after its docstring,
        one `try` statement: its body is the single statement `return
        g(*args, **kwargs)`, it has one or more `except` clauses, each of
        them the single statement `return <literal>`, and no `else` or
        `finally`. It takes nothing but `*args` and `**kwargs`, and `g` is
        a variable of an enclosing function holding the plain Python
        function `fn` links as `__wrapped__`.

    Notes:
        Where the wrapped function raises, the wrapper returns a clause's
        literal or lets the exception through, so nothing is read of a
        call that raises. The definition is read from the source of
        `fn`'s own code object, whose names must match it.
    """
    import textwrap
    if type(fn) is not types.FunctionType or fn.__closure__ is None:
        return None
    wrapped = vars(fn).get("__wrapped__")
    if type(wrapped) is not types.FunctionType or "__wrapped__" in vars(wrapped) \
            or call_suspends(fn) is not None or call_suspends(wrapped) is not None \
            or fn.__defaults__ or fn.__kwdefaults__:
        return None
    code = fn.__code__
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(code)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return None
    fdef = tree.body[0] if tree.body else None
    if not isinstance(fdef, ast.FunctionDef) or fdef.name != code.co_name:
        return None
    args = fdef.args
    if args.posonlyargs or args.args or args.kwonlyargs or args.defaults \
            or args.vararg is None or args.kwarg is None:
        return None
    body = strip_docstring(fdef.body)
    if len(body) != 1 or type(body[0]) is not ast.Try:
        return None
    attempt = body[0]
    if attempt.orelse or attempt.finalbody or not attempt.handlers \
            or len(attempt.body) != 1 or not isinstance(attempt.body[0], ast.Return):
        return None
    call = attempt.body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and len(call.args) == 1 and isinstance(call.args[0], ast.Starred)
            and isinstance(call.args[0].value, ast.Name)
            and call.args[0].value.id == args.vararg.arg
            and len(call.keywords) == 1 and call.keywords[0].arg is None
            and isinstance(call.keywords[0].value, ast.Name)
            and call.keywords[0].value.id == args.kwarg.arg):
        return None
    caught = []
    for handler in attempt.handlers:
        if len(handler.body) != 1 or not isinstance(handler.body[0], ast.Return) \
                or not isinstance(handler.body[0].value, ast.Constant):
            return None
        if handler.name is not None and handler.name not in caught:
            caught.append(handler.name)
    held = call.func.id
    if code.co_varnames != (args.vararg.arg, args.kwarg.arg, *caught) \
            or held not in code.co_freevars or held in (args.vararg.arg, args.kwarg.arg):
        return None
    try:
        if _cell(fn, held) is not wrapped:
            return None
    except (ValueError, IndexError):
        return None
    return wrapped


def _dispatches_to_wrapped(fn) -> bool:  # :draft
    """Intent:
        Whether `fn` is the wrapper `functools.singledispatch` builds, with
        nothing registered but the function it wraps, called with at least
        one positional argument: it looks the first argument's class up in
        a registry whose only entry is `object`, finds the wrapped
        function for every class, and calls it on the same arguments.

    Notes:
        The wrapper is recognised by the code object `singledispatch`
        defines for it, whose only names are `TypeError` (raised for a
        call with no positional argument) and `__class__`. The registry
        and the cache of earlier lookups are read from the closure of its
        `dispatch`; a cache entry for anything else leaves it unread. The
        call's positional count comes from `call_keywords`.
    """
    import functools

    def nested(name):
        found = [c for c in functools.singledispatch.__code__.co_consts
                 if isinstance(c, types.CodeType) and c.co_name == name]
        return found[0] if len(found) == 1 else None
    code = fn.__code__
    if code is not nested("wrapper") or code.co_freevars != ("dispatch", "funcname") \
            or set(code.co_names) != {"TypeError", "__class__"} \
            or not _CALL_POSITIONAL.get():
        return False
    wrapped = vars(fn).get("__wrapped__")
    try:
        dispatch = _cell(fn, "dispatch")
        if type(dispatch) is not types.FunctionType or dispatch.__code__ is not nested("dispatch"):
            return False
        registry, cache = _cell(dispatch, "registry"), _cell(dispatch, "dispatch_cache")
        return wrapped is not None and type(registry) is dict and list(registry) == [object] \
            and registry[object] is wrapped and all(v is wrapped for v in list(cache.values()))
    except (ValueError, AttributeError, TypeError, IndexError):
        return False


def _passes_through(fn) -> bool:  # :draft
    """Intent:
        Whether the Python function `fn` is a wrapper whose definition is,
        after its docstring, the single statement `return g(*args,
        **kwargs)`, or the lambda `lambda *args, **kwargs: g(*args,
        **kwargs)`, taking nothing but `*args` and `**kwargs` and handing
        both on unchanged, where `g` is a variable of an enclosing function
        that holds the function `fn` links as `__wrapped__`: the call runs
        that function on the same arguments and returns or raises what it
        does. The definition is read from the source of `fn`'s own code
        object, whose names must match it.

    Notes:
        Two more spellings hand on the same arguments. `**{**kwargs}` is a
        new dict of the same keywords. `*args[::-1]` is the same positional
        arguments when there is at most one, so it is read only where the
        wrapped function is a plain Python function taking at most one
        positional argument: a call with two or more is refused by that
        function with a TypeError in either order.

        A wrapper that also takes keyword-only parameters, each with a
        default (`def w(*args, _log=print, **kwargs)`), keeps a keyword of
        that name for itself and hands on every other argument. It is read
        only for a call known to pass none of those keywords
        (`call_keywords`).
    """
    import textwrap
    import types
    code = fn.__code__
    if code.co_flags & (inspect.CO_GENERATOR | inspect.CO_COROUTINE
                        | inspect.CO_ASYNC_GENERATOR | inspect.CO_ITERABLE_COROUTINE):
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(code)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return False
    if code.co_name == "<lambda>":
        lambdas = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)]
        if len(lambdas) != 1 or lambdas[0].lineno != 1:
            return False
        args, call = lambdas[0].args, lambdas[0].body
    else:
        fdef = tree.body[0] if tree.body else None
        if not isinstance(fdef, ast.FunctionDef) or fdef.name != code.co_name:
            return False
        body = strip_docstring(fdef.body)
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            return False
        args, call = fdef.args, body[0].value
    kept = tuple(a.arg for a in args.kwonlyargs)
    if kept:
        passed = _CALL_KEYWORDS.get()
        if passed is None or passed & set(kept) \
                or any(default is None for default in args.kw_defaults) \
                or set(fn.__kwdefaults__ or ()) != set(kept):
            return False
    elif fn.__kwdefaults__:
        return False
    if args.posonlyargs or args.args or args.vararg is None \
            or args.kwarg is None or args.defaults or fn.__defaults__:
        return False
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and len(call.args) == 1 and isinstance(call.args[0], ast.Starred)
            and len(call.keywords) == 1 and call.keywords[0].arg is None):
        return False
    positional, keywords = call.args[0].value, call.keywords[0].value
    wrapped = getattr(fn, "__wrapped__", None)
    reversed_ = isinstance(positional, ast.Subscript) \
        and isinstance(positional.slice, ast.Slice) \
        and positional.slice.lower is None and positional.slice.upper is None \
        and isinstance(positional.slice.step, ast.UnaryOp) \
        and isinstance(positional.slice.step.op, ast.USub) \
        and isinstance(positional.slice.step.operand, ast.Constant) \
        and type(positional.slice.step.operand.value) is int \
        and positional.slice.step.operand.value == 1
    if reversed_:
        if type(wrapped) is not types.FunctionType or "__wrapped__" in vars(wrapped) \
                or wrapped.__code__.co_argcount > 1 \
                or wrapped.__code__.co_flags & inspect.CO_VARARGS:
            return False
        positional = positional.value
    if isinstance(keywords, ast.Dict) and keywords.keys == [None] \
            and len(keywords.values) == 1:
        keywords = keywords.values[0]
    if not (isinstance(positional, ast.Name) and positional.id == args.vararg.arg
            and isinstance(keywords, ast.Name) and keywords.id == args.kwarg.arg):
        return False
    held = call.func.id
    if code.co_varnames != (*kept, args.vararg.arg, args.kwarg.arg) \
            or held not in code.co_freevars or fn.__closure__ is None:
        return False
    try:
        cell = fn.__closure__[code.co_freevars.index(held)].cell_contents
    except ValueError:
        return False
    return wrapped is not None and cell is wrapped


def _guard_code(factory) -> "types.CodeType | None":
    """Intent:
        The code object of the `wrapper` function that the decorator a
        mathema guard factory returns defines (`enforce_domain` and its
        siblings each define `decorator`, which defines `wrapper`). Every
        wrapper such a guard builds runs this one code object.
    """
    def nested(code, name):
        found = [c for c in code.co_consts
                 if isinstance(c, types.CodeType) and c.co_name == name]
        return found[0] if len(found) == 1 else None
    decorator = nested(factory.__code__, "decorator")
    return None if decorator is None else nested(decorator, "wrapper")


def _cell(function, name):
    """Intent:
        What the variable `name` of an enclosing function holds for
        `function`.

    Raises:
        ValueError: `function` closes over no variable of that name, or
            the variable is not set.
    """
    return function.__closure__[function.__code__.co_freevars.index(name)].cell_contents


@dataclass(frozen=True)
class _GuardReading:
    """Intent:
        The arguments a mathema guard wrapper reads before it calls the
        function it wraps: `covered`, the parameters whose argument it
        judges (None when it may judge any of them); `judged_by_domain`,
        the ones among them an `enforce_domain` guard judges against its
        domain and nothing else; and `violation`, that guard's own
        judgement `violation(name, value)`, None for a value it lets
        through.
    """
    covered: "frozenset | None"
    judged_by_domain: frozenset = frozenset()
    violation: object = None


def _guard_reading(fn) -> "_GuardReading | None":  # :draft
    """Intent:
        What the wrapper `fn` reads of its arguments, when it is one a
        mathema guard built; None for any other object. Each guard is
        recognised by the code object its wrapper runs (`_guard_code`) and
        read from that wrapper's own closure.

        `enforce_domain` binds the arguments to the wrapped function's
        signature and judges the ones its domain names, and the ones its
        likeness guard holds; with missing-value
        policies it also reads the parameter each `raises` policy names,
        and every parameter when such a policy names none or carries a
        premise. `enforce_dimensions` judges the parameters its plan gives
        a shape, and every parameter when a declared premise is enforced.
        `enforce_structure` judges the parameters a structure is declared
        on. `enforce_range` reads no argument. Each hands the same
        arguments on.
    """
    from .. import authoring
    from ..policy import Policy
    if type(fn) is not types.FunctionType or fn.__closure__ is None:
        return None
    code = fn.__code__
    try:
        if code is _guard_code(authoring.enforce_domain):
            check, policies = _cell(fn, "_check"), _cell(fn, "policies")
            if not policies and vars(fn).get("__mathema_domain_check__") is not check:
                return None
            violation = _cell(check, "_violation")
            merged = _cell(violation, "merged_domain")
            held_likeness = _cell(violation, "guarded_likeness")
            if type(merged) is not dict or not all(type(k) is str for k in merged) \
                    or type(held_likeness) is not dict \
                    or not all(type(k) is str for k in held_likeness) \
                    or type(policies) is not list:
                return None
            judged = frozenset(merged) | frozenset(held_likeness)
            by_policy: set = set()
            for policy in policies:
                if type(policy) is not Policy:
                    return _GuardReading(None)
                if policy.behaviour != "raises":
                    continue
                if policy.premise or not policy.parameter:
                    return _GuardReading(None)
                by_policy.add(policy.parameter)
            return _GuardReading(judged | by_policy, judged - by_policy, violation)
        if code is _guard_code(authoring.enforce_dimensions):
            entry = _cell(fn, "entry")
            if vars(fn).get("__mathema_dimension_check__") != (entry, _cell(fn, "leave")):
                return None
            plan, premises = _cell(entry, "plan"), _cell(entry, "premises")
            if premises or type(plan.params) is not dict \
                    or not set(plan.elements) <= set(plan.params):
                return _GuardReading(None)
            return _GuardReading(frozenset(plan.params))
        if code is _guard_code(authoring.enforce_structure):
            declared = _cell(fn, "declared")
            if type(declared) is not dict:
                return _GuardReading(None)
            return _GuardReading(frozenset(declared))
        if code is _guard_code(authoring.enforce_range):
            return _GuardReading(frozenset())
    except (ValueError, AttributeError, TypeError, IndexError):
        return None
    return None


def _guard_admits(violation, param: str, bound, resolution=None) -> bool:  # :draft
    """Intent:
        Whether an `enforce_domain` guard lets through every value the
        finite set `bound` gives the parameter: the guard's own judgement
        (`violation`) is None for each member, a missing value the set
        lists being judged at every value the parameter's `resolution`
        (a `MissingDefaults`, `NO_ANNOTATION` when not given) realises it
        as, the values the claim's own points give it. False for a
        domain that is not a finite set, and for a listed missing value
        none of whose values can be built here.
    """
    from ..domain import (ABSENT, NO_ANNOTATION, Domain, _as_domain, _is_enumerated,
                          _Sentinel, realise_sentinel)
    resolution = resolution if resolution is not None else NO_ANNOTATION
    try:
        dom = _as_domain(bound)
        if not _is_enumerated(dom):
            return False
        members = [v for piece in dom.pieces for v in piece]
        if isinstance(dom, Domain) and dom.absent:
            members.append(ABSENT)
        for member in members:
            values = [member]
            if isinstance(member, _Sentinel):
                values = realise_sentinel(member, resolution.members,
                                          resolution.absence)
                if not values:
                    return False
            if any(violation(param, value) is not None for value in values):
                return False
    except Exception:
        return False
    return True


def parameters_no_wrapper_reads(fn, params, domain: "dict | None" = None,
                                structures_admit: bool = False,
                                missing: "dict | None" = None) -> frozenset:  # :draft
    """Intent:
        The parameters among `params` whose argument reaches the function's
        body untouched by anything between the call of `fn` and that body:
        all of them when `fn` is a plain Python function, or a method bound
        to an instance of one. Under wrappers that link the function as
        `__wrapped__`, a parameter stays only when every wrapper on the way
        is one whose own definition is read as leaving it alone: a wrapper
        that hands its arguments on unchanged (`_passes_through`, a
        `staticmethod`, an instance whose `__call__` hands over), the
        `functools.lru_cache` wrapper, and a mathema guard for the
        parameters it does not judge (`_guard_reading`). Any other wrapper
        may read every argument, and none stays.

        With `domain`, the sets a claim binds parameters to, a parameter an
        `enforce_domain` guard judges against its domain also stays when
        the guard lets through every member of the parameter's finite set
        (`_guard_admits`): the guard reads each value and hands it on.
        `missing` maps a parameter to the resolution its listed missing
        values are realised with (`NO_ANNOTATION` for one not in it).
        `structures_admit` says the same of every `enforce_structure`
        guard: each is already shown to let through the value the call
        passes, so the parameters it judges stay.

    Notes:
        `lru_cache` hashes each argument. The missing values a domain lists
        are realised as `None`, a float nan and the scalar markers of the
        array libraries, each of which hashes.
    """
    import functools
    from .. import authoring
    from .._instance_callable import hands_over_to_wrapped
    left = frozenset(params)
    for _ in range(16):
        if type(fn) is types.MethodType:
            fn = fn.__func__
            continue
        try:
            inner = vars(fn).get("__wrapped__") if type(fn) is types.FunctionType \
                else getattr(fn, "__wrapped__", None)
        except Exception:
            return frozenset()
        if inner is None:
            return left if type(fn) is types.FunctionType else frozenset()
        if type(fn) is types.FunctionType:
            reading = _guard_reading(fn)
            if reading is not None:
                if reading.covered is None:
                    return frozenset()
                if structures_admit and fn.__code__ is _guard_code(authoring.enforce_structure):
                    fn = inner
                    continue
                admitted = frozenset(
                    p for p in reading.judged_by_domain & left
                    if domain is not None and p in domain
                    and _guard_admits(reading.violation, p, domain[p],
                                      (missing or {}).get(p)))
                left -= reading.covered - admitted
            elif not _passes_through(fn):
                return frozenset()
        elif type(fn) is not getattr(functools, "_lru_cache_wrapper", None) \
                and type(fn) is not staticmethod and not hands_over_to_wrapped(fn):
            return frozenset()
        fn = inner
    return frozenset()


def structure_guards(fn) -> list:  # :draft
    """Intent:
        The structures each `enforce_structure` guard among the wrappers
        `fn` links as `__wrapped__` judges, one `{parameter: properties}`
        per guard, outermost first, each read from the guard's own closure
        (`_guard_code`).
    """
    from .. import authoring
    out: list = []
    for _ in range(16):
        if type(fn) is types.MethodType:
            fn = fn.__func__
            continue
        if type(fn) is types.FunctionType and fn.__closure__ is not None \
                and fn.__code__ is _guard_code(authoring.enforce_structure):
            try:
                declared = _cell(fn, "declared")
            except (ValueError, IndexError):
                declared = None
            out.append(declared if type(declared) is dict else None)
        try:
            fn = getattr(fn, "__wrapped__", None)
        except Exception:
            fn = None
        if fn is None:
            break
    return out


def hashes_its_arguments(fn) -> bool:  # :draft
    """Intent:
        Whether something between the call of `fn` and the function's body
        hashes the arguments: a `functools.lru_cache` wrapper among the
        wrappers `fn` links as `__wrapped__`, which raises TypeError for an
        argument that does not hash (a list). True as well when the
        wrappers cannot be followed to the function.
    """
    import functools
    cache = getattr(functools, "_lru_cache_wrapper", None)
    for _ in range(16):
        if type(fn) is cache:
            return True
        try:
            inner = fn.__func__ if type(fn) is types.MethodType \
                else getattr(fn, "__wrapped__", None)
        except Exception:
            return True
        if inner is None:
            return False
        fn = inner
    return True


def _wrapper_name(fn) -> str:
    """Intent:
        The wrapper's own name and place: its code's qualified name, its
        module's name and first line for a Python function, its type's
        qualified name and module otherwise.
    """
    import types
    if type(fn) is types.FunctionType:
        code = fn.__code__
        name = getattr(code, "co_qualname", code.co_name)
        module = fn.__globals__.get("__name__") if isinstance(fn.__globals__, dict) else None
        where = f"module {module} line" if isinstance(module, str) else "line"
        return f"the function `{name}` ({where} {code.co_firstlineno})"  # :draft
    cls = type(fn)
    return f"an instance of `{cls.__qualname__}` (module {cls.__module__})"  # :draft


def wrapper_refusal(fn) -> "str | None":
    """Intent:
        Why derive reads no body for `fn` when it is a wrapper a
        decorator bound in place of the function its `def` compiled (it
        links that function as `__wrapped__`, as `functools.wraps`
        does), naming the wrapper; None when `fn` is the function
        itself, or every wrapper down to it is one whose call is read
        (`_wrapper_is_read`).
    """
    seen = 0
    while seen < 16:
        try:
            inner = getattr(fn, "__wrapped__", None)
        except Exception:
            inner = None
        if inner is None:
            return None
        if not _wrapper_is_read(fn):
            # :draft
            return (f"the object called is {_wrapper_name(fn)}, which links the "
                    f"function as `__wrapped__`, and what it does around the call is "
                    f"not read")
        fn = inner
        seen += 1
    return "the function is wrapped more than 16 times over"  # :draft


def innermost(fn):
    """Intent:
        The function under every wrapper `fn` links as `__wrapped__`.
    """
    seen = 0
    while seen < 16:
        try:
            inner = getattr(fn, "__wrapped__", None)
        except Exception:
            inner = None
        if inner is None:
            return fn
        fn = inner
        seen += 1
    return fn


def lift(fn, facts, max_callee_depth: int = 3, domain: dict | None = None,
        _ctx: "_LiftCtx | None" = None, _opaque: "OpaqueRegistry | None" = None) -> "Lifted | None":
    """Translate a function body to a sympy expression. Only a loop-free,
    branch-free, non-recursive, all-scalar body is attempted; everything
    else returns None rather than guessing at a closed form; this gate
    is unaffected by `domain`, which never lets *this* function's own
    branches through (that's lift_conditioned()'s job); it only ever
    widens what a *callee* can resolve, below.

    A call this body makes to a name that isn't a known math function
    (_SYMPY_FUNCS) but does resolve to a real, plain Python function;
    `_display(np.minimum(r, R_CLIP))`'s `_display`, say, isn't refused
    outright: `_try_inline_callee` recursively lifts the callee (this
    same function, one step further down) and substitutes its own
    parameters with this call site's argument expressions, up to
    `max_callee_depth` levels deep (mirrors docstring.docstring_sync()'s
    own `max_callee_depth`, the same concept applied to code/docstring
    sync rather than proof). If the callee itself has a branch, `domain`,
    `fn`'s own declared domain, over `fn`'s own parameters; lets
    `_try_inline_callee` derive a domain for the callee's parameters too
    (only for a bare-parameter-passthrough call-site argument, see
    _derive_passthrough_domain) and try lift_conditioned() on it as a
    fallback. This doesn't weaken lift()'s own contract for `fn`: the
    proof's claimed validity was already scoped to `domain` by
    try_prove()'s own quantifier-clause wrapping regardless of whether
    lift() itself consulted it, so a callee resolved this way is no less
    sound than one resolved directly in `fn`'s own body would be.
    `_ctx` is private, only `_try_inline_callee` passes it, to carry
    the shrinking depth budget and the set of already-inlined callees
    (cycle protection) down through a recursive lift() call; an external
    caller only ever sets `max_callee_depth`/`domain`. `_opaque` is
    likewise private, `_try_inline_callee` forwards the caller's own
    registry so an opaque value means the same thing throughout a
    callee-inlining chain; an external caller never sets it (a fresh
    registry is built automatically)."""
    if facts.tree is None or facts.loops or facts.branch_count or facts.recursion:
        return None
    if call_suspends(innermost(fn)) is not None or wrapper_refusal(fn) is not None:
        return None
    if not facts.params or any(k in SEQUENCE_KINDS for k in facts.param_kinds.values()):
        return None

    _sp, _sc = _method_ctx_fields(fn, facts)
    ctx = _ctx or _LiftCtx(globals_ns=module_scope(fn),
                           depth=max_callee_depth, seen=frozenset({id(fn)}),
                           domain=domain or {},
                           unmodified=frozenset(_unmodified_params(facts.tree, set(facts.params))),
                           self_param=_sp, self_class=_sc)
    opaque = _opaque if _opaque is not None else OpaqueRegistry()
    params, aggregate = _bind_params(fn, facts)
    env = dict(params)
    from ._normalize import normalized_body
    body = normalized_body(fn, facts)

    kind, result, _failure = _walk_lift_body(body, env, ctx, allow_raise=False, opaque=opaque)
    if kind != "value":
        return None

    result = (tuple(_simplify_maybe_array(r) for r in result) if isinstance(result, tuple)
             else _simplify_maybe_array(result))
    # an inlined sibling method can introduce field symbols the caller
    # itself never read (present_value reads self.face, its inlined
    # discount reads self.rate): fold them into the symbol table so
    # claim text and domains can name them like any other field
    for _sym in (set() if isinstance(result, (tuple, _SymbolicArray))
                 else getattr(result, "free_symbols", set())):
        _name = str(_sym)
        _root = _name.split(".", 1)[0]
        if "." in _name and _root in facts.params and _name not in params:
            params[_name] = _sym
            aggregate[_root] = (aggregate.get(_root) or []) + [_name]
    display = _display_value(result)
    from ..grammar import render_canonical
    return Lifted(expr=result, params=params, sig_params=list(facts.params),
                  aggregate=aggregate, unicode=render_canonical(display)[0],
                  latex=sympy.latex(display), opaque=opaque)


from .._raise_reading import ReadRaise, UnreadRaise, read_raise_path  # noqa: E402,F401
