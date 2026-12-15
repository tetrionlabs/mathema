# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The soundness gates at the derive->Probe seam, beside the
corroboration engine they drive: `_corroboration_gate` (no derive
disproof survives unless an executed in-domain point reproduces it
against the real function; an unreproduced one downgrades to unknown
with the engine-bug flag), `_float_companion` (the `<name>[float]`
claim a derive proof spawns: the same relation executed against the
real code in float, at the domain's corners and sampled interior
points), and `_point_evaluator`, the injected-dependency builder both
(and the corroboration engine) run on.

The gates consume `conjecture`'s claim plumbing (`_validate`,
`_SAFE_FUNCS`) through call-time imports: `conjecture` imports this
module at load, this module reaches back only when a gate actually
runs, so the import graph stays acyclic."""
from __future__ import annotations

from . import _exits, _shapes
from ._exact_side import F_CALL, f_slot
from ._math_vocab import MATH_CONSTANTS
from .records import Probe
from .runtime_types import SEQUENCE_KINDS


def _conjecture_bits():
    """The claim-plumbing names the evaluator needs from conjecture,
    resolved at call time (see the module docstring's cycle note)."""
    from .conjecture import InvalidConjecture, _SAFE_FUNCS, _validate
    return InvalidConjecture, _SAFE_FUNCS, _validate


_EXTREME = 1e10

# the name suffix, and the family, of a derive claim's computation
# companion
FLOAT_SUFFIX = "[float]"
FLOAT_FAMILY = "is_numerically_stable"


def computation_line_of(meta: "dict | None") -> "str | None":
    """The claim a row is the computation line of (`shift` for
    `shift[float]`), read from its meta, or None for any other row. An
    empty-input line is tagged with the claim it belongs to as well, but
    it is a line of its own family (`is_empty_safe`), not the
    computation."""
    meta = meta or {}
    parent = meta.get("mathema.companion_of")
    if parent and meta.get("mathema.family") in (None, FLOAT_FAMILY):
        return parent
    return None


# the authored route that states the mathematics alone: adjudicated as
# a derive claim, spawning no float companion
MATH_ONLY_ROUTE = "derive:math_only"


def _integer_bound(bound) -> bool:
    """Intent:
        Whether a declared bound admits integers only: a `Z`/`N` domain
        (a subset of one included) or a finite set of whole numbers.
        What a parameter's values ARE is read off its domain, whatever
        its annotation says.
    """
    from .domain import bound_assumptions
    if isinstance(bound, (frozenset, set)):
        return bool(bound) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            and v == v and abs(v) != float("inf") and v == int(v)
            for v in bound)
    try:
        return bool((bound_assumptions(bound) or {}).get("integer"))
    except Exception:
        return False


def passed_not_called(lhs: str, rhs: "str | None", names) -> frozenset:
    """Intent:
        The names among `names` (a claim's `let`-bound functions) that
        the claim's sides pass as an argument of a call and never call:
        `stage` in `describe(stage) == "(float) -> float"`. Such a name
        stands for the bound object itself. A name that is called
        anywhere (`g(x)`, `h(g, g(x))`), or only stands on a side of
        its own (`f =:= g`), is not one.
    """
    import ast
    passed: set = set()
    called: set = set()
    for text in (lhs, rhs):
        try:
            tree = ast.parse(text or "0", mode="eval")
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):
                called.add(node.func.id)
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                if isinstance(arg, ast.Name):
                    passed.add(arg.id)
    return frozenset((passed - called) & set(names or ()))


class _PointRejected(Exception):
    """A premise part with no value at a point, or one its comparison
    cannot apply to: the point is outside the premise."""


def _whole_tuples(bound) -> bool:
    """Intent:
        Whether `bound` is a finite set listing whole tuples (`{(),
        ("network",)}`), sentinels beside them allowed: a choice among
        those values, with no space of elements to draw from.
    """
    from .domain import Domain, _Sentinel
    if isinstance(bound, Domain):
        if bound.dims or not bound.pieces \
                or not all(isinstance(p, frozenset) for p in bound.pieces):
            return False
        members = [v for p in bound.pieces for v in p]
    elif isinstance(bound, frozenset):
        members = list(bound)
    else:
        return False
    values = [v for v in members if not isinstance(v, _Sentinel) and v is not None]
    return bool(values) and all(isinstance(v, tuple) for v in values)


def _point_evaluator(cj, fn, facts, cj_domain, bound_funcs, assum=(),
                     cap=None, reach=None, sequences=False,
                     exact=False, holes=None, exact_premises=False,
                     decimal_line=False):
    """Intent:
        Build the injected dependencies the corroboration engine needs
        for THIS claim: `evaluate(point)` decides the original claim's
        relation at a concrete point by calling the real `fn` (True =
        holds, False = a genuine counterexample, None = can't tell);
        `probe_finite(point)` returns a computation-failure detail
        (a raise, a NaN, an inf or a deviation past a magnitude-scaled
        tolerance where the relation fails), None where the code
        agrees, or a `corroboration.Undecided` reason where the claim's
        own side has no value, exact or float; `admits(point)` is
        in-domain-and-assumption membership; `sample(name, rng)` draws
        a value respecting the parameter's declared bound; `exact`
        drops the default allowance, so a claim with no declared
        tolerance is compared with none (`~=` within ε, which is what
        it states); `corners` are the domain's
        corner points; `reach` is the magnitude an unbounded direction
        runs to; plus the free-variable `names`.

    Notes:
        `None` when the claim can't be numerically evaluated at all (a
        calculus form d/lim/integrate, or an uncompilable law): the
        caller then marks a disproof uncorroborated and spawns no float
        companion. An unbounded direction runs to `cap`, the claim's
        resolved pseudo-infinity range, when one applies, else to `reach`
        when given (the float companion's large magnitude, sampled
        log-uniformly so moderate magnitudes are visited too), else to
        +-`_EXTREME`. A sequence parameter is evaluable only with
        `sequences=True`: `sample` then draws a list (respecting a
        declared per-element bound) and `admits` requires a list whose
        every element the bound admits; a matrix coordinate (a claim
        space of two axes) draws a list of rows, and a table coordinate
        a dict of equal-length columns. `holes`, `{param: [value,
        ...]}`, are the hole values a container's slots admit: a draw
        carries them at `_floor.HOLE_RATE`, and `admits` accepts them. A
        coordinate whose domain is integer-only reaches `fn` as an int,
        corners included. With `decimal_line`, a point where a `Decimal`
        operation rounded is judged by its executed values like any
        other (the computation line in `Decimal`), and
        `evaluate.decimal_rounded()` still names the rounding.
    """
    import math
    from .domain import (_as_int_if_whole, bound_to_sympy_set,
                         domain_contains, operational_domain)
    from .probing import (ComplexResult,
                          _bound_is_complex, _fmt_value, _is_matrix_value,
                          _synth, complex_is_a_raise,
                          ExecutedMissing, LastCall, classified,
                          holds_inf, holds_nan, inputs_missing,
                          is_complex_value, missing_class,
                          plain_value,
                          values_agree, values_differ)
    InvalidConjecture, _SAFE_FUNCS, _validate = _conjecture_bits()
    kinds = {p: facts.param_kinds.get(p, "unknown") for p in facts.params}
    # the gates verify VALUE claims by calling fn at a point; a
    # non-value relation or a bundled (dataclass/dict) parameter isn't
    # reproducible this way, and a sequence parameter only when the
    # caller asked for list-valued points
    seq_names = {p for p, k in kinds.items() if k in SEQUENCE_KINDS}
    # a parameter whose binding states a space is a container whatever
    # kind the body suggested; a table stays a table, its space bounding
    # every column
    seq_names |= {p for p, k in kinds.items()
                  if k != "table" and _shapes.dims_of(cj_domain.get(p))}
    # a sequence parameter the claim never reads takes its value from an
    # expression over the claim's own variables (`f(c.parts)`), and one
    # bound to a finite set of whole tuples is drawn as one of them:
    # neither is drawn as a sequence. A claim with no variable of its
    # own (`f([1.0]) == 3`) is a ground claim, checked at the call it
    # writes, not here
    from .conjecture import _names_in_claim
    claim_reads = _names_in_claim(cj)
    has_variables = any(n in cj_domain for n in claim_reads)
    seq_names = {p for p in seq_names
                 if (p in claim_reads or not has_variables)
                 and not _whole_tuples(cj_domain.get(p))}
    if seq_names and not sequences:
        return None
    # a table coordinate is a container too when list-valued points were
    # asked for: a dict of columns, each a sequence
    table_names = ({p for p, k in kinds.items() if k == "table"}
                   if sequences else set())
    mat_names = {p for p in seq_names
                 if len(getattr(cj_domain.get(p), "dims", ()) or ()) >= 2}
    hole_values = {p: list(v) for p, v in (holes or {}).items() if v}
    if cj.relation not in ("==", "~=", "!=", "<=", ">=", "<", ">"):
        return None
    extra = frozenset(bound_funcs)
    from . import _indexed
    indexed = _indexed.uses_indexed_form(cj.lhs) or _indexed.uses_indexed_form(cj.rhs)
    bound_indices: set = set()
    try:
        if indexed:
            extra = extra | frozenset(_indexed.INDEXED_FORMS)
        code_l, aux_l = _validate(cj.lhs, set(kinds), extra)
        code_r, aux_r = _validate(cj.rhs, set(kinds), extra) if cj.rhs else (None, set())
        if indexed:
            # a Sum/Prod index is bound over its summand: it is no
            # coordinate of the point, even when a parameter shares its
            # name
            code_l, aux_l, bound_l = _indexed.compile_indexed(
                cj.lhs, aux_l, set(kinds))
            bound_r: set = set()
            if cj.rhs:
                code_r, aux_r, bound_r = _indexed.compile_indexed(
                    cj.rhs, aux_r, set(kinds))
            bound_indices = bound_l | bound_r
    except (InvalidConjecture, ValueError):
        return None
    # the computation allowance (`_allowance`): a declared tolerance, an
    # exact comparison, or the default rule against the exact side
    from ._allowance import (exact_side_at, float_miss, largest_miss,
                             reference_side, relation_within)
    from ._tolerance import bare as _bare
    from .conjecture import _exact_slack
    if decimal_line:
        # the computation line in Decimal: a declared tolerance, else none
        declared = cj.tolerance if cj.tolerance is not None else _exact_slack(cj)
    else:
        declared = _exact_slack(cj) if exact else cj.tolerance
    claim_side = reference_side(cj)
    # the gap and the result's magnitude at the last miss
    miss: list = [None]
    # how far the float sides missed the relation at the last point
    # compared, and the allowance applied there (`_allowance.float_miss`)
    precision: list = [None]
    # the largest gap a pass of `==`, `<=` or `>=` fell within, as
    # `(gap, allowance, point)`
    passed: list = [None]
    # whether a Decimal operation rounded at the last point evaluated
    # (`_decimal_rounding.watched`)
    rounded: list = [None]
    from ._decimal_rounding import (UNSEEN, beyond_rounding, holds_decimal,
                                    may_touch_decimal, touched_decimal,
                                    watched)
    # whether a point's computation can reach decimal arithmetic, so its
    # calls are read for the decimal contexts' own methods, and whether
    # the last point evaluated is the first to show it does
    touches_decimal = [may_touch_decimal(fn, *(bound_funcs or {}).values())]
    learned: list = [False]
    # why the last point evaluated has no value to compare, when a side
    # is a None the return type does not declare (`undeclared_none_words`)
    no_value: list = [None]

    def _within(lv, rv, input_scaled: float = 0.0, point=None):
        side = claim_side
        if side is None and point is not None:
            side = exact_side_at(cj, code_l, code_r,
                                 {**base_env, **_typed(point)}, None,
                                 {"f": fn_call, **(bound_funcs or {})})
            _reset()
        held = relation_within(lv, rv, cj.relation, declared, input_scaled,
                               side, exact_inequality=cj.tolerance is None)
        if held is False:
            miss[0] = largest_miss(lv, rv, side)
        precision[0] = float_miss(lv, rv, cj.relation, declared,
                                  input_scaled, side)
        if held is True and cj.relation in ("==", "<=", ">=") \
                and precision[0] is not None and precision[0][0] > 0 \
                and (passed[0] is None or precision[0][0] > passed[0][0]):
            passed[0] = (*precision[0], dict(point or {}))
        return held
    # `ε`/`eps`/`epsilon` in a law is the claim's tolerance, a fixed
    # value, never a free variable to sample
    eps_names = (aux_l | aux_r) & {"eps", "epsilon", "ε"}
    # a parameter the claim never reads (a literal fills it, or its
    # default does) is no coordinate of the point
    from .conjecture import _names_in_claim
    read = _names_in_claim(cj)
    names = [p for p in kinds if p not in bound_indices and p in read] + sorted(
        (aux_l | aux_r) - MATH_CONSTANTS.keys() - eps_names)
    # raises from the function under test (or a bound function) are
    # tagged so the evaluators below can tell a genuine in-domain raise,
    # which IS a failure of a value claim, per the pedantic raise
    # rule, from a raise in the law's own plumbing, which proves
    # nothing about the claim; a non-finite RESULT from the function is
    # tagged the same way, since an inf or NaN the law's own arithmetic
    # produced says nothing about the code either
    calls_raised = [None]
    # the first callee that returned a nan or an infinity for finite,
    # non-missing arguments, as the witness text ("f returned inf")
    calls_nonfinite: list = [None]
    # the first callee that returned a nan for arguments holding an
    # infinity and no nan or missing value: the infinity is a point the
    # claim names, and a nan there is no value
    calls_nan_at_infinity: list = [None]
    # the points where both sides had no value at an infinity
    undefined_at: list = []
    # every call of the function under test at the last point evaluated,
    # and the claim's sides there (None when either raised)
    point_calls: list = []
    last_sides: list = [None]
    # the calls the function under test (or a bound function) made at
    # the current point, for the executed missing inputs
    f_calls = LastCall()
    from .probing import parameter_defaults
    f_calls.defaults = parameter_defaults(fn)
    executed = ExecutedMissing()
    from .probing import signature_defaults
    executed.defaults = signature_defaults(fn)
    from ._missing_words import DrawTally
    tally = DrawTally()
    from ._missing_words import declared_optional_return
    declared_return = declared_optional_return(fn)
    # a claim stating None as a side declares the absence, as the return
    # type would
    from ._missing_words import claim_states_none
    states_none = claim_states_none(cj)

    def _tag(callee, label):
        # a complex result under a real claim counts as a raise too
        complex_raises = complex_is_a_raise(callee, cj_domain)
        from .conjecture import _is_under_test
        under_test = label == "f" or _is_under_test(callee, fn)

        def _wrapped(*a, **kw):
            try:
                out = _exits.call(callee, *a, **kw)
            except Exception as exc:
                calls_raised[0] = type(exc).__name__
                if under_test:
                    f_calls.calls.append(("raised", type(exc).__name__, a, kw))
                    point_calls.append(("raised", _exits.exception_name(exc), a, kw))
                raise
            if under_test:
                f_calls.calls.append(("returned", out, a, kw))
                point_calls.append(("returned", out, a, kw))
            if complex_raises and is_complex_value(out):
                calls_raised[0] = "a complex result"
                raise ComplexResult(label, out)
            if calls_nan_at_infinity[0] is None and holds_nan(out) \
                    and _infinite_arguments(a, kw):
                calls_nan_at_infinity[0] = f"{label} returned nan"
            if calls_nonfinite[0] is None and isinstance(out, float) \
                    and (out != out or abs(out) == float("inf")) \
                    and _finite_arguments(a, kw):
                calls_nonfinite[0] = (
                    f"{label} returned "
                    f"{'nan' if out != out else '-inf' if out < 0 else 'inf'}")
            elif calls_nonfinite[0] is None and isinstance(out, complex) \
                    and (holds_nan(out) or holds_inf(out)) \
                    and _finite_arguments(a, kw):
                # a NaN or an infinity in either component is no value
                calls_nonfinite[0] = (
                    f"{label} returned nan" if holds_nan(out) else
                    f"{label} returned {_fmt_value(complex(out))}")
            elif calls_nonfinite[0] is None and _is_matrix_value(out) \
                    and (holds_nan(out) or holds_inf(out)) \
                    and _finite_arguments(a, kw):
                # an array holding a NaN or an infinity, element by
                # element the same as a scalar result
                calls_nonfinite[0] = (
                    f"{label} returned an array holding "
                    + ("nan" if holds_nan(out) else "an infinity"))
            return out
        return _wrapped

    def _reset():
        calls_raised[0] = None
        calls_nonfinite[0] = None
        calls_nan_at_infinity[0] = None
        f_calls.reset()
        executed.last_classified = False

    from .conjecture import (UnreadPremise, _lists_sentinel, _names_missing,
                             premise_link_holds)

    policies: list = []

    def _policy(p):
        # the parameter's missing-value defaults, read once
        if not policies:
            from .types import missing_policy_from_signature
            try:
                policies.append(missing_policy_from_signature(fn))
            except Exception:
                policies.append({})
        return policies[0].get(p)

    def _admitted(point) -> bool:
        # a hole or absence the claim does not name as its own point
        return any(inputs_missing([v]) and not _lists_sentinel(cj_domain.get(p))
                   and not _names_missing(cj_domain.get(p), v, _policy(p))
                   for p, v in point.items())

    def _f_returned_none() -> bool:
        # whether a call of the function under test at this point
        # returned None
        return any(kind == "returned" and out is None
                   for kind, out, _a, _kw in point_calls)

    def _record_returned_none(point, lv, rv):
        # a None f returned from present inputs: filed for the absence
        # policy line, as declared by the return type or as introduced
        # against it
        if lv is None or rv is None:
            if declared_return:
                executed.returned_absent(dict(point), declared_return)
            else:
                from .policy import record_introduced
                record_introduced(dict(point))

    def _classify(point, raised, sides=()):
        # at a missing input, a raise or a missing output is classified
        # into the executed missing inputs and not judged; so is every
        # call at a hole or absence the claim only admits, which the
        # policy lines judge. True when it was. A law that calls no
        # function has its own sides as output
        at_missing = _admitted(point) or classified(
            point.values(), f_calls.outputs() or list(sides), raised)
        f_calls.record(executed, point)
        if at_missing:
            executed.classified += 1
            executed.last_classified = True
        return at_missing

    from .runtime_types import calling
    from ._linalg_eval import FUNCTIONS as _VECTOR_FUNCS
    from ._exact_premises import premise_functions
    from ._premises import _premise_op
    from .conjecture import DEFAULT_TOLERANCE
    from .probing import DEFAULT_RELATIVE_TOLERANCE
    premise_allowance = ((0.0, 0.0) if exact_premises
                         else (DEFAULT_TOLERANCE, DEFAULT_RELATIVE_TOLERANCE))
    from ._linalg_eval import as_array, law_callable
    from .conjecture import _bound_for_arrays
    from .matrices import _numpy
    # a claim over vectors or matrices evaluates them as arrays, so
    # `2 * xs` scales and `xs + ys` adds elementwise, never a list
    # repeated or concatenated; the function still receives its own
    # runtime type and its result is read back as an array
    as_arrays = bool(seq_names or table_names) and _numpy() is not None
    fn_call = calling(fn, facts)
    original_bound = dict(bound_funcs or {})
    if as_arrays:
        fn_call = law_callable(fn_call)
        bound_funcs = {name: _bound_for_arrays(v)
                       for name, v in bound_funcs.items()}
    # the function and the bound functions as the exact reading runs
    # them: each body read exactly (`_exact_body.exact_callee`), a body
    # the reading cannot follow faithfully refusing the point
    exact_callees: list = [None]

    def _exact_callees() -> dict:
        if exact_callees[0] is None:
            from ._exact_body import exact_callee
            f_exact = calling(exact_callee(fn), facts)
            if as_arrays:
                f_exact = law_callable(f_exact)
            bound = {}
            for name, v in original_bound.items():
                t = exact_callee(v)
                bound[name] = _bound_for_arrays(t) if as_arrays else t
            exact_callees[0] = {"f": f_exact, **bound}
        return exact_callees[0]
    from .conjecture import _fill_value, _refill_caller
    executed.refill_at = _refill_caller(fn_call)
    from ._missing_policy import record_fills
    executed.fills = {**{p: fill for p in kinds
                         if (fill := _fill_value(cj_domain.get(p))) is not None},
                      **record_fills(fn, [p for p in kinds if not cj_domain.get(p)])}
    from ._missing_policy import Presence
    executed.presence = Presence(dict(kinds), {p: cj_domain.get(p) for p in kinds})
    as_itself = passed_not_called(cj.lhs, cj.rhs, original_bound)
    base_env = {"f": _tag(fn_call, "f"), F_CALL: _tag(fn_call, "f"), **_SAFE_FUNCS,
                **_VECTOR_FUNCS, **MATH_CONSTANTS,
                **{name: (original_bound[name] if name in as_itself
                          else _tag(v, name))
                   for name, v in bound_funcs.items()},
                **{name: (_bare(cj.tolerance, f"{name} in the claim")
                          if cj.tolerance is not None else 1e-9)
                   for name in eps_names},
                **(_indexed.indexed_env() if indexed else {})}
    from .records import pseudo_infinity_range
    if cap is not None:
        cap_lo, cap_hi = pseudo_infinity_range(cap)
    elif reach is not None:
        cap_lo, cap_hi = -float(reach), float(reach)
    else:
        cap_lo, cap_hi = -_EXTREME, _EXTREME

    from . import _floor
    from .conjecture import _table_columns
    table_columns = {p: _table_columns(p, cj, facts) for p in table_names}
    int_names = {name for name in names
                 if _integer_bound(cj_domain.get(name))
                 or kinds.get(name) in ("int", "bool")}
    language_names = {name for name in names
                      if getattr(cj_domain.get(name), "base_type", None) == "L"}
    # coordinates the claim quantifies over the complex plane: drawn,
    # cornered and compared as complex values
    complex_names = {name for name in names
                     if _bound_is_complex(cj_domain.get(name))}

    def _typed(point):
        # a whole-number coordinate of an integer domain is passed as an
        # int, the value the probe route draws there; a float would make
        # `range(n)` raise where the claim is about integers
        return {n: (_as_int_if_whole(v) if n in int_names else
                    as_array(v) if as_arrays and n in seq_names | table_names
                    and isinstance(v, (list, tuple, dict)) else v)
                for n, v in point.items()}

    def _values(point):
        last_sides[0] = None
        point_calls.clear()
        # the bindings are the globals, so a Sum/Prod term (a lambda)
        # resolves f and the point's coordinates too
        env = {"__builtins__": {}, **base_env, **_typed(point)}
        lv = eval(code_l, env)
        rv = eval(code_r, env) if code_r is not None else 0
        last_sides[0] = (plain_value(lv), plain_value(rv))
        return last_sides[0]

    def _nan_unread(point, lv, rv) -> bool:
        # whether the claim's sides never read a nan f returned: they
        # come out the same with every nan in f's output filled by v,
        # 2v and 0.9v (v = 1)
        if holds_nan(lv) or holds_nan(rv):
            return False
        from ._missing_policy import _same_output
        from .conjecture import _nan_filled
        saved = (calls_raised[0], calls_nonfinite[0])
        try:
            for fill in (1.0, 2.0, 0.9):
                env = {"__builtins__": {}, **base_env, **_typed(point),
                       f_slot(code_l, code_r): lambda *a, _fill=fill, **k:
                       _nan_filled(fn_call(*a, **k), _fill)}
                try:
                    lf = eval(code_l, env)
                    rf = eval(code_r, env) if code_r is not None else 0
                except Exception:
                    return False
                if not (_same_output(plain_value(lf), lv)
                        and _same_output(plain_value(rf), rv)):
                    return False
            return True
        finally:
            calls_raised[0], calls_nonfinite[0] = saved

    def _real(v):
        # a plain real number the relation can compare, not a bool,
        # string, None, complex, list, tuple, or NaN (inf is allowed:
        # _relation_holds compares it natively)
        return (isinstance(v, (int, float)) and not isinstance(v, bool)
                and v == v)

    def _complex_pair(lv, rv):
        # two numbers, at least one of them complex
        return (any(isinstance(v, complex) for v in (lv, rv))
                and all(isinstance(v, (int, float, complex))
                        and not isinstance(v, bool) for v in (lv, rv)))

    def _array_relation(lv, rv, point):
        # an array result compared element by element: a NaN the code
        # computed from inputs that are not missing is no value and
        # fails (a missing input was compared by kind before this)
        if holds_nan(lv) or holds_nan(rv):
            return False
        return _within(lv, rv, point=point)

    def _reads_exactly(point) -> bool:
        # whether the claim's sides read exactly at the point, the calls
        # the computation made there kept
        from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
        made = (list(f_calls.calls), calls_raised[0], calls_nonfinite[0])
        try:
            sides = _with_timeout(lambda: exact_as_written(point),
                                  FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            sides = None
        f_calls.calls = made[0]
        calls_raised[0], calls_nonfinite[0] = made[1], made[2]
        return sides is not None

    def evaluate(point):
        learned[0] = False
        no_value[0] = None
        _reset()
        precision[0] = None
        rounded[0] = None
        try:
            with watched(touches_decimal[0] or holds_decimal(
                    list(point.values()))) as watch:
                lv, rv = _values(point)
        except Exception as e:
            # a raise FROM THE FUNCTION at an in-domain point is a
            # genuine failure of a value claim (the pedantic raise
            # rule), so it reproduces a disproof, and so does a claim
            # side with no value there (no real value, an index outside
            # a sequence it reads, a division by zero), except at a
            # missing input, where it is classified; any other plumbing
            # raise stays inconclusive
            if _classify(point, bool(calls_raised[0])):
                return None
            from .conjecture import claim_side_has_no_value
            return False if (calls_raised[0] or claim_side_has_no_value(e)
                             or isinstance(e, (IndexError, ZeroDivisionError))) \
                else None
        if _classify(point, False, (lv, rv)):
            return None
        if _both_undefined(lv, rv) and _infinite_arguments(
                tuple(point.values()), {}):
            # both sides have no value at an infinity the claim names:
            # the point is undecided, never a counterexample
            undefined_at.append(dict(point))
            return None
        if watch.unread(lv, rv):
            # a Decimal from a run not read: every later point is read
            touched_decimal(fn, *(bound_funcs or {}).values())
            touches_decimal[0] = learned[0] = True
        if watch.rounded:
            rounded[0] = watch.reason
        if watch.rounded and not decimal_line:
            # a Decimal operation rounded: the sides are neither the
            # mathematics nor float64 values, and the point is undecided
            # unless the relation fails by more than the rounding can
            # account for
            if beyond_rounding(
                    lv, rv, cj.relation, watch.precision,
                    lambda a, b: relation_within(
                        a, b, cj.relation, declared, 0.0, claim_side,
                        exact_inequality=cj.tolerance is None)):
                return False
            return None
        if (holds_decimal(lv) or holds_decimal(rv)) \
                and not decimal_line and not _reads_exactly(point):
            # a Decimal no watched context rounded, with no exact
            # reading: it may have rounded where no flag was read, and is
            # read as a rounded one at the smallest precision watched
            rounded[0] = UNSEEN
            if beyond_rounding(
                    lv, rv, cj.relation, watch.precision,
                    lambda a, b: relation_within(
                        a, b, cj.relation, declared, 0.0, claim_side,
                        exact_inequality=cj.tolerance is None)):
                return False
            return None
        if calls_nonfinite[0] is not None and calls_nonfinite[0].endswith("nan") \
                and _nan_unread(point, lv, rv):
            # a nan in a slot of f's result the claim never reads (a
            # first difference the claim slices away) is no failure
            calls_nonfinite[0] = None
        if calls_nonfinite[0] is not None:
            # a nan or an infinity the code returned for finite inputs
            # is no value: against a value every relation fails. Two
            # sides overflowing toward the same infinity are one
            # extended-real point and agree, as equal sides, unless a
            # side read exactly is finite; a NaN is the absence of a
            # value and agrees with nothing
            if _same_no_value(lv, rv) and not _finite_exactly(point):
                return cj.relation in ("==", "~=", "<=", ">=")
            return False
        if not inputs_missing(point.values()) \
                and "absent" in (missing_class(lv), missing_class(rv)):
            # a None from present inputs is the absence policy line's
            # fact; absence compares as absence (None agrees with None
            # under == and ~=, and fails against a value, under != and
            # under an ordering)
            from ._missing_words import absence_agrees
            _record_returned_none(point, lv, rv)
            if absence_agrees(lv, rv, cj.relation):
                # both sides absent agree, unless f's own None is one the
                # return type does not declare, which is no value
                if not declared_return and not states_none \
                        and _f_returned_none():
                    from ._missing_words import undeclared_none_words
                    no_value[0] = undeclared_none_words(fn)  # :draft
                    return False
                return True
            if declared_return and (lv is None or rv is None):
                return None
            return False
        if _complex_pair(lv, rv) and not (holds_nan(lv) or holds_nan(rv)):
            if (holds_inf(lv) or holds_inf(rv)) and not calls_nonfinite[0]:
                # an infinity only the law's own arithmetic produced
                return None
            return _within(lv, rv, point=point)
        if _is_matrix_value(lv) or _is_matrix_value(rv):
            return _array_relation(lv, rv, point)
        if _real(lv) and _real(rv):
            if (abs(lv) == float("inf") or abs(rv) == float("inf")) \
                    and not calls_nonfinite[0]:
                # an infinity only the law's own arithmetic produced
                # (the function returned finite values) says nothing
                # about the code
                return None
            # an overflow the function itself returned is an executed
            # value like any other: if the relation fails on it, that
            # is a counterexample (the overflow rule)
            return _within(lv, rv, point=point)
        # non-numeric result: an EQUALITY relation still compares
        # exactly (None vs a real number is a genuine mismatch, so an
        # opaque disproof reproduces), and ordering over non-orderable
        # values proves nothing. A NaN computed from inputs that are not
        # missing, a scalar or an element of an array or list, is no
        # value and fails every relation, `!=` included: it agrees with
        # nothing, another NaN included (the no-value rule; a missing
        # input was compared by kind before this)
        if holds_nan(lv) or holds_nan(rv):
            return False
        from ._exact_side import holds_number
        if holds_number(lv) and holds_number(rv):
            # a side the code returned as an exact number (a Fraction):
            # the claim's own side is read exactly against it, its
            # literals as written (`returned_exactly`)
            sides = returned_exactly(point)
            if sides is not None:
                return _within(sides[0], sides[1], point=point)
        if cj.relation in ("==", "~=", "!="):
            try:
                equal = bool(lv == rv)
            except Exception:
                return None
            from ._exact_side import holds_number
            if holds_number(lv) and holds_number(rv):
                # two numbers compared by their own equality (a Fraction
                # or Decimal result): no allowance, no miss
                precision[0] = (0.0, 0.0)
            return equal if cj.relation != "!=" else not equal
        return None

    # the executed missing inputs both evaluators record, read by
    # the routes that build a record from this kit
    evaluate.executed = executed  # type: ignore[attr-defined]
    evaluate.undefined_at = undefined_at  # type: ignore[attr-defined]
    evaluate.drawn = tally  # type: ignore[attr-defined]

    def _finite_exactly(point) -> bool:
        # two float sides at the same infinity stand for a finite value
        # when a side read exactly is finite: the code overflowed
        from ._exact_side import some_side_is_finite
        saved = (calls_raised[0], calls_nonfinite[0])
        held = some_side_is_finite(code_l, code_r,
                                   {**base_env, **_typed(point)},
                                   {"f": fn_call, **(bound_funcs or {})})
        calls_raised[0], calls_nonfinite[0] = saved
        return held

    def _exact_decision(point) -> "bool | None":
        # the claim's sides read exactly, the function's results as the
        # exact values it returned (`_exact_side`): whether the relation
        # holds within the computation allowance there, None when the
        # sides cannot be computed exactly
        from ._exact_side import exact_sides
        env = {**base_env, **_typed(point)}
        exact = exact_sides(code_l, code_r, env,
                            {"f": fn_call, **(bound_funcs or {})})
        _reset()
        if exact is None:
            return None
        return _within(exact[0], exact[1], point=point)

    def probe_finite(point):
        tally.add(point)
        # a computation failure only: a raise from the code, a NaN
        # or an inf the code returned where the relation then fails, or
        # a deviation past a MAGNITUDE-SCALED tolerance (so a correct
        # large-magnitude identity is not flagged, only catastrophic
        # cancellation or a real break is). An inf that still satisfies
        # the relation is fine; a non-numeric result is inconclusive,
        # never a flag.
        _reset()
        try:
            lv, rv = _values(point)
        except Exception as e:
            # a raise from the function under test is a computation
            # failure (a raise at a missing input is classified), and so
            # is a claim side with no value (no real value, an index
            # outside a sequence it reads, a division by zero); the
            # law's own plumbing failing otherwise says nothing about
            # the code, and is no agreement either
            if _classify(point, bool(calls_raised[0])):
                return None
            from .conjecture import claim_side_has_no_value
            if calls_raised[0]:
                return f"the computation raises {calls_raised[0]} here"
            if calls_nonfinite[0]:
                # the code gave no value at a finite input, whatever the
                # claim's own float side does there
                return (f"{calls_nonfinite[0]}, and an infinity or a nan "
                        f"for a finite input is no value")
            if isinstance(e, (IndexError, ZeroDivisionError)):
                return (f"the claim's own expression raises "
                        f"{type(e).__name__} here ({e})")
            if claim_side_has_no_value(e):
                return f"the claim's own side has no real value here ({e})"
            # the claim's own side read exactly, the code's results as
            # the values it returned; else the point is undecided
            from ._exact_side import exact_sides
            from .corroboration import Undecided
            _reset()
            exact = exact_sides(code_l, code_r,
                                {**base_env, **_typed(point)},
                                {"f": fn_call, **(bound_funcs or {})})
            _reset()
            held = None if exact is None else _within(exact[0], exact[1])
            if held is None:
                return Undecided(f"the claim's own side raised "
                                 f"{type(e).__name__} ({e})")
            if held:
                return None
            return ("the relation fails on the executed values, the "
                    "claim's own side read exactly")
        if _classify(point, False, (lv, rv)):
            return None
        if not inputs_missing(point.values()) \
                and "absent" in (missing_class(lv), missing_class(rv)):
            from ._missing_words import (absence_agrees, absence_words,
                                         undeclared_none_words)
            _record_returned_none(point, lv, rv)
            if absence_agrees(lv, rv, cj.relation) and not declared_return \
                    and not states_none and _f_returned_none():
                return undeclared_none_words(fn)
            if absence_agrees(lv, rv, cj.relation) or declared_return:
                return None
            return (f"the computation returns None here "
                    f"({_fmt_value(lv)} vs {_fmt_value(rv)}), "
                    f"{absence_words(lv, rv, cj.relation)}")
        if inputs_missing(point.values()) and (holds_nan(lv) or holds_nan(rv)
                                               or None in (lv, rv)):
            # the code returned a value at a missing input and the law's
            # side holds no value there
            if _within(lv, rv, point=point) is False:
                return (f"the relation fails at a missing input "
                        f"({_fmt_value(lv)} {cj.relation} {_fmt_value(rv)})")
            return None
        if calls_nonfinite[0] is not None and calls_nonfinite[0].endswith("nan") \
                and _nan_unread(point, lv, rv):
            # a nan in a slot of f's result the claim never reads (a
            # first difference the claim slices away) is no failure
            calls_nonfinite[0] = None
        if calls_nonfinite[0] is not None:
            # no value at a finite input: an overflow, a pole, a nan.
            # Two sides at the same infinity are one extended-real
            # point and agree, as equal sides; a NaN, or an infinity
            # against a value, is a failure
            if _same_no_value(lv, rv) and cj.relation in ("==", "~=",
                                                          "<=", ">=") \
                    and not _finite_exactly(point):
                return None
            if calls_nonfinite[0].endswith("nan"):
                return (f"the computation returns NaN here "
                        f"({calls_nonfinite[0]})")
            return (f"{calls_nonfinite[0]}, and an infinity for a finite "
                    f"input is no value")
        if _complex_pair(lv, rv):
            # over C: equality and closeness within a magnitude-scaled
            # tolerance; an infinity or a NaN only the law's own
            # arithmetic produced says nothing about the code
            if holds_nan(lv) or holds_nan(rv) or holds_inf(lv) \
                    or holds_inf(rv) or cj.relation not in ("==", "~=", "!="):
                return None
            if _within(lv, rv):
                return None
            return (f"the relation fails on the executed values "
                    f"({_fmt_value(complex(lv))} {cj.relation} "
                    f"{_fmt_value(complex(rv))}), past the allowance")
        if _is_matrix_value(lv) or _is_matrix_value(rv):
            if holds_nan(lv) or holds_nan(rv) or holds_inf(lv) \
                    or holds_inf(rv):
                # only the law's own arithmetic: the code's own no-value
                # results were read above
                return None
            # the claim read exactly decides where it can be: a float
            # claim side that rounds the way the code does would agree
            # with it and hide the code's error
            exact = _exact_decision(point)
            if exact is True:
                return None
            if exact is False:
                return ("the relation fails on the executed values, the "
                        "claim's own side read exactly")
            held = _array_relation(lv, rv, point)
            if held is None or held:
                return None
            return (f"the relation fails on the executed values ({lv!r} "
                    f"{cj.relation} {rv!r}), past the allowance")
        if any(isinstance(v, float) and v != v for v in (lv, rv)):
            if calls_nan_at_infinity[0] and not calls_nonfinite[0]:
                return (f"the computation returns NaN here "
                        f"({calls_nan_at_infinity[0]} at an infinity the "  # :draft
                        f"claim names)")
            return ("the computation returns NaN here"
                    if calls_nonfinite[0] else None)
        if not (_real(lv) and _real(rv)):
            return None
        overflowed = any(abs(v) == float("inf") for v in (lv, rv))
        if overflowed and not calls_nonfinite[0]:
            return None
        exact = None if overflowed else _exact_decision(point)
        if exact is True:
            return None
        if exact is False:
            return (f"the relation fails on the executed values ({lv!r} "
                    f"{cj.relation} {rv!r} in float), the claim's own side "
                    f"read exactly")
        if _within(lv, rv):
            return None
        if overflowed:
            return (f"the computation overflows to inf here, and the "
                    f"relation fails on the executed values ({lv!r} "
                    f"{cj.relation} {rv!r})")
        return (f"the relation fails on the executed values ({lv!r} "
                f"{cj.relation} {rv!r}), past the allowance")

    def _ends(bound):
        # the bound's (lo, hi) as floats, +-inf for an unbounded end
        if isinstance(bound, tuple):
            return float(bound[0]), float(bound[1])
        try:
            sset = bound_to_sympy_set(bound)
            return float(sset.inf), float(sset.sup)
        except Exception:
            return None

    def _wide_draw(name, rng, lo, hi):
        # a log-uniform magnitude out to the reach, so an unbounded
        # direction is visited at moderate AND at large magnitudes
        top = max(math.log10(max(abs(cap_lo), abs(cap_hi), 1.0)), 0.0)
        magnitude = 10.0 ** rng.uniform(-3.0, top)
        if math.isinf(lo) and math.isinf(hi):
            value = magnitude if rng.random() < 0.5 else -magnitude
        elif math.isinf(hi):
            value = lo + magnitude
        else:
            value = hi - magnitude
        value = min(max(value, cap_lo if math.isinf(lo) else lo),
                    cap_hi if math.isinf(hi) else hi)
        return int(round(value)) if name in int_names else value

    # under a pseudo-infinity, a declared unbounded direction samples
    # out to it and no further
    sample_domain = (operational_domain(cj_domain, (cap_lo, cap_hi))[0]
                     if cap is not None else cj_domain)

    from .probing import _synth_dict
    from .symbolic._base import _dict_key_tree
    dict_keys = {name: (_dict_key_tree(facts.tree, name) if facts.tree is not None else {})
                 for name in names if kinds.get(name) == "dict"}

    from . import dimensions as _dims
    from .types import shapes_from_signature
    try:
        resolver = _dims.resolve(facts, shapes_from_signature(fn),
                                 claim_domain=cj_domain)
    except _dims.DimensionConflict:
        resolver = None
    # the sequence coordinates whose axes a marker or a binding names or
    # fixes are drawn to the plan: a fixed size is that size and a shared
    # name agrees across the point; an anonymous 1-D axis keeps the
    # free draw
    planned = {n for n in seq_names if resolver is not None
               and resolver.shapes.get(n) is not None
               and resolver.shapes[n].ndim >= 1
               and any(a is not None for a in resolver.shapes[n].axes)}
    # a table whose row count a dimension shares with another axis, or a
    # binding fixes, is drawn to the plan as well
    tied = resolver.tied_keys() if resolver is not None else set()
    tied_tables = {n for n in table_names if resolver is not None
                   and resolver.key(n, 0) in tied}
    first_planned = next((n for n in names
                          if n in planned or n in tied_tables), None)
    point_sizes: dict = {}

    def _draw_point_sizes(name, rng):
        # a point's coordinates are drawn in `names` order, so the first
        # planned coordinate draws the point's sizes and the rest reuse
        # them
        if name == first_planned or not point_sizes:
            point_sizes.clear()
            point_sizes.update(resolver.draw_sizes(rng))

    def _planned_draw(name, rng, b):
        _draw_point_sizes(name, rng)
        if resolver.shapes[name].ndim == 1:
            return _synth("sequence", rng, b,
                          length=point_sizes.get(resolver.key(name, 0)))
        return resolver.synth(name, point_sizes,
                              lambda: _synth("float", rng, b), rng)

    def sample(name, rng):
        # an unbounded parameter samples within the pseudo-infinity
        # range (or the reach), so a declared range bounds the draws
        # too, not only the corners
        b = sample_domain.get(name)
        if name in mat_names and name not in planned:
            # a matrix: rows of element draws, square when its two axes
            # share a name
            n_rows, n_cols = _floor.sizes(cj_domain.get(name), rng, (2, 4), ndim=2)
            rows = [[_synth("float", rng, b) for _ in range(n_cols)]
                    for _ in range(n_rows)]
            return _floor.gapped_rows(rows, hole_values.get(name, []), rng, 0)[0]
        if name in seq_names:
            # a sequence's declared bound is per element
            if name in planned:
                v = _planned_draw(name, rng, b)
                if resolver.shapes[name].ndim == 1:
                    return _floor.gapped(v, hole_values.get(name, []), rng, 0)[0]
                return _floor.gapped_rows(v, hole_values.get(name, []), rng, 0)[0]
            (length,) = _floor.sizes(cj_domain.get(name), rng)
            return _floor.gapped(_synth("sequence", rng, b, length=length),
                                 hole_values.get(name, []), rng, 0)[0]
        if name in table_names:
            # a table: one equal-length column per name the claim or the
            # body reads
            if name in tied_tables:
                _draw_point_sizes(name, rng)
                length = point_sizes[resolver.key(name, 0)]
            else:
                (length,) = _floor.sizes(cj_domain.get(name), rng)
            from .conjecture import _column_bound
            return {c: _floor.gapped(_synth("sequence", rng,
                                            _column_bound(cj_domain.get(f"{name}.{c}"), b),
                                            length=length),
                                     hole_values.get(name, []), rng, 0)[0]
                    for c in table_columns[name]}
        if name in complex_names:
            # both components, each inside the pseudo-infinity range
            # when one applies
            b = cj_domain.get(name)
            if isinstance(b, tuple):
                c1, c2 = complex(b[0]), complex(b[1])
                z = complex(rng.uniform(min(c1.real, c2.real),
                                        max(c1.real, c2.real)),
                            rng.uniform(min(c1.imag, c2.imag),
                                        max(c1.imag, c2.imag)))
            else:
                z = complex(_synth("complex", rng, b))
            if cap is None:
                return z
            return complex(min(max(z.real, cap_lo), cap_hi),
                           min(max(z.imag, cap_lo), cap_hi))
        if reach is not None and cap is None:
            ends = (-math.inf, math.inf) if b is None else _ends(b)
            if ends is not None and (math.isinf(ends[0]) or math.isinf(ends[1])):
                return _wide_draw(name, rng, *ends)
        if kinds.get(name) == "dict":
            # a mapping parameter carries the keys the body reads, as
            # the probe draws it, so a missing key is never the failure
            return _synth_dict(dict_keys.get(name, {}), rng)
        if b is None:
            b = (cap_lo, cap_hi)
        return _synth(kinds.get(name, "float"), rng, b)

    # a premise is a question about the domain, so its reductions are
    # computed exactly; the law itself stays in float
    premise_words = premise_functions(_VECTOR_FUNCS)

    def column_bound(name, column):
        # the element domain a path binding (`for df.w in [0, 1]^n`)
        # states for one column of a table, None when it states none
        bound = cj_domain.get(f"{name}.{column}")
        if bound is None:
            return None
        from .conjecture import _column_bound
        return _column_bound(bound, None)

    def _element_ok(n, e, bound):
        # an element inside the declared per-element bound, or a hole
        # the slot admits
        if hole_values.get(n) and missing_class(e) is not None:
            return True
        return isinstance(e, (int, float)) and domain_contains(e, bound)

    def _within_cap(e, bound):
        # under a pseudo-infinity an element runs along its unbounded
        # directions to the cap and no further; a declared finite end
        # stays the claim's own, and a hole is judged by its slot
        if isinstance(e, bool) or not isinstance(e, (int, float)) or e != e:
            return True
        from .probing import _element_range
        span = _element_range(bound, (cap_lo, cap_hi))
        return span is None or span[0] <= e <= span[1]

    from .domain import path_bindings_hold as _paths_hold
    # the parameters the claim binds paths into (`o.lines[*].qty`): a
    # path binding is a filter on the member
    path_bound_names = {n for n in names
                        if any(k.startswith(n + ".") or k.startswith(n + "[")
                               for k in cj_domain)}

    def admits(point):
        for n in seq_names | table_names:
            # a sequence coordinate is a container of the shape its
            # binding states (a matrix a list of rows, a table a dict of
            # columns), each element inside the declared per-element
            # bound or a hole the slot admits
            v = point.get(n)
            bound = cj_domain.get(n)
            dims = _shapes.dims_of(bound)
            if dims:
                shape = _shapes.observed_shape(v)
                if shape is None or not _shapes.fits(shape, dims):
                    return False
                elements = list(_shapes.leaves(v))
            elif n in table_names:
                if not isinstance(v, dict):
                    return False
                # a column its own binding bounds holds its elements there
                for c, col in v.items():
                    col_bound = column_bound(n, c)
                    if col_bound is not None and not all(
                            _element_ok(n, e, col_bound) for e in col):
                        return False
                elements = [e for col in v.values() for e in col]
            elif isinstance(v, (list, tuple)):
                elements = list(v)
            else:
                return False
            if bound is not None and not all(_element_ok(n, e, bound)
                                             for e in elements):
                return False
            if cap is not None and not all(_within_cap(e, bound)
                                           for e in elements):
                return False
        for n in names:
            bound = cj_domain.get(n)
            v = point.get(n)
            if bound is None or v is None or n in seq_names | table_names:
                continue
            if n in hole_values and missing_class(v) is not None:
                # a missing value the parameter's completed domain admits
                continue
            if n in language_names or isinstance(v, complex):
                # a language coordinate is judged by its language and a
                # complex one as a complex value, never coerced to a real
                if not domain_contains(v, bound):
                    return False
                continue
            try:
                fv = float(v)
                fv = int(fv) if fv.is_integer() else fv
            except (TypeError, ValueError, OverflowError):
                continue
            if not domain_contains(fv, bound):
                return False
        for n in path_bound_names:
            # a member where a path reaches a value outside its bound, or
            # no value the bound does not admit, is outside the claim's
            # domain
            if n in point and not _paths_hold(point[n], n, cj_domain):
                return False
        if resolver is not None and not resolver.agrees(point):
            # parameters bound to one dimension name with different
            # sizes: the point is outside the claim's domain
            return False
        ops = {"<=": lambda x, y: x <= y, ">=": lambda x, y: x >= y,
               "<": lambda x, y: x < y, ">": lambda x, y: x > y,
               "==": lambda x, y: values_agree(x, y, *premise_allowance)
               is True,
               "!=": lambda x, y: values_differ(x, y, *premise_allowance)}

        def _relation_holds(a_l, a_rel, a_r) -> bool:
            try:
                env = {**base_env, **premise_words, **_typed(point)}
                al = eval(compile(a_l, "<a>", "eval"), {"__builtins__": {}}, env)
                ar = eval(compile(a_r, "<a>", "eval"), {"__builtins__": {}}, env)
            except Exception:
                raise _PointRejected from None
            try:
                return bool(_premise_op(ops[a_rel], a_rel,
                                        *premise_allowance)(al, ar))
            except TypeError:
                raise _PointRejected from None
        for a_l, a_rel, a_r in assum:
            if a_rel not in ops and a_rel != "or":
                continue
            try:
                if not premise_link_holds(a_l, a_rel, a_r, _relation_holds):
                    return False
            except (_PointRejected, UnreadPremise):
                return False
        return True

    def _endpoint(name, which):
        # the domain's edge in one direction, at the cap/reach when that
        # direction is unbounded, stepped just inside an open end (an
        # integer domain's open end steps to the next integer)
        bound = cj_domain.get(name)
        if bound is None:
            return cap_lo if which == "lo" else cap_hi
        ends = _ends(bound)
        if ends is None:
            return cap_lo if which == "lo" else cap_hi
        val = ends[0] if which == "lo" else ends[1]
        if val != val or math.isinf(val):
            return cap_lo if which == "lo" else cap_hi
        if name in int_names:
            val = math.ceil(val) if which == "lo" else math.floor(val)
            if not domain_contains(val, bound):
                val = val + 1 if which == "lo" else val - 1
            return int(val)
        if not domain_contains(val, bound):
            val = math.nextafter(val, math.inf if which == "lo" else -math.inf)
        return val

    import random as _random
    # a corner's sizes: a fixed axis at its size, every other axis at the
    # corner length 3, shared names agreeing
    corner_sizes = resolver.corner_sizes() if resolver is not None else {}

    def _table_corner_rows(name):
        # a table's rows at a corner: the size of its dimension, 3 for a
        # table no dimension names
        key = resolver.key(name, 0) if resolver is not None else None
        return corner_sizes.get(key, 3)

    def _corner_value(name, value):
        # a sequence's corner is a short constant list at the
        # per-element edge, a planned coordinate nested to its axes, a
        # matrix's a small one, a table's short columns
        if name in planned:
            return resolver.synth(name, corner_sizes, lambda: value,
                                  _random.Random(0))
        if name in mat_names:
            dims = tuple(getattr(cj_domain.get(name), "dims", ()) or ())
            n_cols = 2 if len(set(dims[:2])) == 1 else 3
            return [[value] * n_cols for _ in range(2)]
        if name in table_names:
            return {c: [_column_end(name, c, value)] * _table_corner_rows(name)
                    for c in table_columns[name]}
        return [value] * 3 if name in seq_names else value

    def _column_end(name, column, value):
        # a column its own binding bounds takes that binding's edge on the
        # side the table's corner takes
        bound = column_bound(name, column)
        ends = _ends(bound) if bound is not None else None
        if ends is None:
            return value
        which = 0 if value == edges[name][0] else 1
        end = ends[which]
        if end != end or math.isinf(end):
            return value
        if not domain_contains(end, bound):
            end = math.nextafter(end, math.inf if which == 0 else -math.inf)
        return end

    def _language_edges(name):
        # a language coordinate has no numeric ends: its corners are the
        # language's own hazard values, the empty string and the long
        # one where the language has them, else two sampled members
        from .domain import LanguageRef
        from .languages import resolve_language
        values: list = []
        for piece in cj_domain[name].pieces:
            if isinstance(piece, LanguageRef):
                values.extend(resolve_language(piece).hazards())
        by_kind = {h.kind: h.value for h in values}
        first = by_kind.get("empty", values[0].value if values else None)
        last = by_kind.get("length", values[-1].value if values else None)
        if first is None or last is None:
            import random as _random
            drawn = sample(name, _random.Random(0))
            first = drawn if first is None else first
            last = drawn if last is None else last
        return first, last

    def _complex_corners(name):
        # a rectangle's four corners, else the plane's far points on
        # both axes (+-R, +-R*1j at the cap or reach), an excluded
        # point left out
        bound = cj_domain.get(name)
        pieces = (getattr(bound, "pieces", None) or
                  ((bound,) if isinstance(bound, tuple) else ()))
        rect = next((p for p in pieces if isinstance(p, tuple)
                     and any(isinstance(v, complex) for v in p)), None)
        if rect is not None:
            c1, c2 = complex(rect[0]), complex(rect[1])
            points = [complex(re, im) for re in (c1.real, c2.real)
                      for im in (c1.imag, c2.imag)]
        else:
            r = max(abs(cap_lo), abs(cap_hi))
            points = [complex(-r, 0.0), complex(r, 0.0),
                      complex(0.0, -r), complex(0.0, r)]
        kept = [z for z in dict.fromkeys(points)
                if bound is None or domain_contains(z, bound)]
        return kept or points[:1]

    edges = {n: (list(_language_edges(n)) if n in language_names else
                 _complex_corners(n) if n in complex_names else
                 [_endpoint(n, "lo"), _endpoint(n, "hi")]) for n in names}
    for n in names:
        # -0.0 is a float input wherever 0 is in the domain, and code
        # can tell it from 0.0 (atan2, copysign, 1 / x)
        if n in language_names or n in complex_names:
            continue
        lo, hi = edges[n][0], edges[n][-1]
        integral = getattr(cj_domain.get(n), "base_type", None) in ("Z", "N")
        if (isinstance(lo, float) and isinstance(hi, float) and not integral
                and lo <= 0.0 <= hi and domain_contains(-0.0, cj_domain.get(n))
                if cj_domain.get(n) is not None else False):
            edges[n] = [*edges[n], -0.0]
        # a closed infinite end includes the point (ruling E2): the
        # computation executes x = inf there, unless a declared
        # operational infinity bounds the computation
        bound = cj_domain.get(n)
        if cap is None and bound is not None and not integral:
            pieces = getattr(bound, "pieces", None) or (
                (bound,) if isinstance(bound, tuple) else ())
            for piece in pieces:
                if not (isinstance(piece, tuple) and not isinstance(piece, frozenset)
                        and len(piece) == 2):
                    continue
                for end, closed in ((piece[0], getattr(piece, "closed_lo", True)),
                                    (piece[1], getattr(piece, "closed_hi", True))):
                    if isinstance(end, float) and math.isinf(end) and closed \
                            and end not in edges[n]:
                        edges[n] = [*edges[n], end]
    if len(names) <= 6:
        # every corner of the box: 2^k points for k real coordinates
        # (four per complex coordinate)
        import itertools
        corners = [{n: _corner_value(n, v) for n, v in zip(names, choice)}
                   for choice in itertools.product(*(edges[n] for n in names))]
    else:
        corners = [{n: _corner_value(n, edges[n][min(i, len(edges[n]) - 1)])
                    for n in names} for i in (0, 1)]
    # a sequence's magnitude corners (the cancelling pairs, the float
    # limit pair, both within a declared pseudo-infinity), each at the
    # first box corner of the other coordinates
    from .probing import sequence_corners

    def _corner_sequence(name, pair):
        if name in planned:
            import itertools
            cycle = itertools.cycle(pair)
            return resolver.synth(name, corner_sizes, lambda: next(cycle),
                                  _random.Random(0))
        return [pair[i % 2] for i in range(3)]
    for seq in [n for n in names if n in seq_names
                and n not in mat_names and n not in table_names]:
        for pair in sequence_corners(cj_domain.get(seq),
                                     reach=(cap_lo, cap_hi) if cap is not None
                                     else None):
            corners.append({**corners[0], seq: _corner_sequence(seq, pair)})

    def _small_points(admitted=admits):
        # the joint points at a tied dimension's least size, as the probe's
        # guaranteed small draws (`DimResolver.draw_sizes`): vectors of
        # length 1 side by side, and for a matrix 1-by-1, 1-by-m, n-by-1 and
        # 2-by-2. No single container's floor can build one, since its other
        # coordinates come from a corner. Every other coordinate is drawn, a
        # point `admitted` refuses is drawn again, and a size no draw
        # satisfies gives no point
        if resolver is None:
            return []
        sized = [n for n in names if n in planned or n in tied_tables]
        free = {k for k in tied if k not in resolver.fixed
                and not (isinstance(k, str) and k.isdigit())}
        if not any(resolver.key(n, a) in free for n in sized
                   for a in range(resolver.shapes[n].ndim)):
            return []
        spans_matrix = any(resolver.shapes[n].ndim >= 2 for n in sized)
        from ._sampling import _RNG_SEED
        rng = _random.Random(_RNG_SEED + 2)
        rounds = [resolver.draw_sizes(rng, floor=round_)
                  for round_ in ((0, 1, 2) if spans_matrix else (0,))]
        if spans_matrix:
            rounds.append({k: size if k in resolver.fixed
                           or (isinstance(k, str) and k.isdigit()) else 2
                           for k, size in rounds[0].items()})
        points: list = []
        seen: list = []
        for sizes in rounds:
            if sizes in seen:
                continue
            seen.append(sizes)
            for _ in range(_SMALL_POINT_DRAWS):
                point = {n: _small_value(n, sizes, rng) for n in names}
                if admitted(point):
                    points.append(point)
                    break
        return points

    def _small_value(name, sizes, rng):
        # one coordinate of a small point: a sized container at `sizes`,
        # with no holes, else an ordinary draw
        b = sample_domain.get(name)
        if name in tied_tables:
            from .conjecture import _column_bound
            length = sizes[resolver.key(name, 0)]
            return {c: _synth("sequence", rng,
                              _column_bound(cj_domain.get(f"{name}.{c}"), b),
                              length=length)
                    for c in table_columns[name]}
        if name not in planned:
            return sample(name, rng)
        if resolver.shapes[name].ndim == 1:
            return _synth("sequence", rng, b, length=sizes[resolver.key(name, 0)])
        return resolver.synth(name, sizes, lambda: _synth("float", rng, b), rng)

    # this dict is the point-runtime kit; `interfaces.runtime` states
    # its contract (and the narrower obligation of a foreign runner
    # whose callable stands in for fn) so the seam is testable
    def exact_at(point):
        # the claim's sides at a point of exact numbers, the function and
        # the bound functions run on those numbers with their bodies read
        # exactly (`_exact_callees`)
        from ._exact_side import exact_sides
        _reset()
        try:
            return exact_sides(code_l, code_r, {**base_env, **point},
                               _exact_callees(), exact_calls=True)
        finally:
            _reset()

    def returned_exactly(point):
        # the claim's sides on the exact values the code returned at the
        # executed point (`_exact_side.returned_sides`), its literals as
        # written; None where a call returns a value that is not exact,
        # or where a coordinate as written is not the float the code ran
        # on (the code's value is then the value at another point)
        from ._exact_side import returned_sides, to_exact
        typed = _typed(point)
        written = {n: _written_exactly(v) for n, v in typed.items()}
        if any(to_exact(typed[n]) != written[n] for n in typed):
            return None
        _reset()
        try:
            sides = returned_sides(code_l, code_r, {**base_env, **written},
                                   {"f": fn_call, **(bound_funcs or {})},
                                   computed_env={**base_env, **typed})
        finally:
            _reset()
        if sides is not None and code_r is None:
            return sides[0], 0
        return sides

    def exact_as_written(point):
        # the claim's sides at a point of the domain read as written:
        # each float coordinate the decimal it stands for (`repr`), an
        # integer coordinate an int, the function and the bound
        # functions run on those values with their bodies read exactly
        # (`_exact_callees`; a result holding no number, a string, kept
        # as it is); a claim with no right side compares against 0, as
        # the float evaluation does
        from ._exact_side import exact_sides
        typed = _typed(point)
        written = {n: _written_exactly(v) for n, v in typed.items()}
        _reset()
        try:
            sides = exact_sides(code_l, code_r, {**base_env, **written},
                                _exact_callees(),
                                exact_calls=True, opaque_results=True,
                                computed_env={**base_env, **typed})
        finally:
            _reset()
        if sides is not None and code_r is None:
            return sides[0], 0
        return sides

    evaluate.exact_at = exact_at  # type: ignore[attr-defined]
    evaluate.exact_as_written = exact_as_written  # type: ignore[attr-defined]
    evaluate.returned_exactly = returned_exactly  # type: ignore[attr-defined]
    evaluate.last_miss = lambda: miss[0]  # type: ignore[attr-defined]
    # `(miss, allowance)` of the float comparison at the last point
    # evaluated, None where no numbers were compared
    evaluate.last_precision = lambda: precision[0]  # type: ignore[attr-defined]
    # the largest gap a pass fell within over every point evaluated,
    # `(gap, allowance, point)`, None where every pass was exact
    evaluate.largest_pass = lambda: passed[0]  # type: ignore[attr-defined]
    # why the last point evaluated is not counted for its Decimal
    # arithmetic (`_decimal_rounding.REASONS`), None when it is; such a
    # point decided nothing unless it failed beyond the rounding
    evaluate.decimal_rounded = lambda: rounded[0]  # type: ignore[attr-defined]
    # whether the last point evaluated was the first to return a Decimal
    # from a run not read, after which every point is read
    evaluate.learned_decimal = lambda: learned[0]  # type: ignore[attr-defined]

    def last_args():
        # the arguments of f's last returning call at the point
        for kind, _out, args, kwargs in reversed(f_calls.calls):
            if kind == "returned":
                point = dict(zip(list(facts.params), args))
                point.update(kwargs or {})
                return point
        return None
    evaluate.last_args = last_args  # type: ignore[attr-defined]
    # every call of the function under test at the last point evaluated,
    # `(kind, outcome, args, kwargs)` with kind "returned" or "raised",
    # and the claim's two sides there
    evaluate.calls = lambda: list(point_calls)  # type: ignore[attr-defined]
    evaluate.sides = lambda: last_sides[0]  # type: ignore[attr-defined]
    # why the last point evaluated has no value to compare, or None
    evaluate.no_value = lambda: no_value[0]  # type: ignore[attr-defined]
    # the joint points at a tied dimension's least size, `_small_points`
    evaluate.small_points = _small_points  # type: ignore[attr-defined]
    return dict(evaluate=evaluate, probe_finite=probe_finite, admits=admits,
                sample=sample, corners=corners, names=names)


#: how many times a small joint point is drawn before its size is given up
_SMALL_POINT_DRAWS = 32


def _written_exactly(value):
    """Intent:
        A coordinate of a declared finite domain as the number written:
        a finite float the decimal it reads back as (`repr`, a Fraction),
        an int one whose division stays exact (`_exact_side.ExactInt`),
        the elements of a list, tuple, float array or table column the
        same way; anything else (a bool, a string, a missing value, a
        signed zero, an infinity) unchanged.
    """
    import math
    from fractions import Fraction

    from ._exact_side import ExactInt, _np
    np = _np()
    if isinstance(value, bool):
        return value
    if type(value) is int:
        # an integer divides exactly: `n / 2` is the ratio
        return ExactInt(value)
    if isinstance(value, float):
        if not math.isfinite(value) or (value == 0.0
                                        and math.copysign(1.0, value) < 0):
            return value
        return Fraction(repr(value))
    if np is not None and isinstance(value, np.floating):
        return _written_exactly(float(value))
    if np is not None and isinstance(value, np.ndarray) \
            and value.dtype.kind == "f":
        out = np.empty(value.shape, dtype=object)
        for idx, v in np.ndenumerate(value):
            out[idx] = _written_exactly(float(v))
        return out
    if isinstance(value, list):
        return [_written_exactly(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_written_exactly(v) for v in value)
    if isinstance(value, dict):
        return {k: _written_exactly(v) for k, v in value.items()}
    return value


def _fmt_point(point, names):
    """A point rendered for a counterexample string, a float coordinate
    at full precision (`probing._fmt_coordinate`), discrete/string
    coords (a string domain member) as-is."""
    parts = []
    for n in names:
        if n not in point:
            continue
        v = point[n]
        from .probing import _fmt_coordinate
        if isinstance(v, str):
            from .probing import spell_text
            parts.append(f"{n} = {spell_text(v)}")
            continue
        capped = _shapes.witness_text(v)
        if capped is not None:
            # a large vector or matrix prints its shape, a first row and
            # a count; the full value rides in the counterexample's
            # arguments
            parts.append(f"{n} = {capped}")
            continue
        from ._called_text import called_text, received_as
        called = called_text(received_as(n, v))
        if called is not None:
            # the argument as the call received it
            parts.append(f"{n} = {called}")
            continue
        parts.append(f"{n} = {_fmt_coordinate(v)}" if isinstance(v, float)
                     else f"{n} = {v!r}")
    return ", ".join(parts)


def _sequence_witness(witness, seq_names):
    """Intent:
        A symbolic witness with each sequence parameter's element
        coordinates reassembled into a list the real function can be
        called with. A fold's disproof names its witness per element
        (`x[0]`, `x[L - 1]`, `x[k]`) beside an integer length symbol
        (`L`); the list has that length, the concretely indexed
        elements at their positions and a symbolically indexed
        element's value everywhere else.

    Notes:
        A sequence whose length can't be read off the witness is left
        out, so the corroboration search samples that parameter
        instead. Every other coordinate passes through unchanged, and
        an empty or absent witness comes back as given.
    """
    import re as _re
    if not witness or not seq_names:
        return witness
    out = dict(witness)
    for p in seq_names:
        entries = {}
        for key, value in witness.items():
            m = _re.fullmatch(rf"{_re.escape(p)}\[(.+)\]", str(key))
            if m is not None and isinstance(value, (int, float)):
                entries[m.group(1).strip()] = float(value)
        for key in [k for k in out if str(k).startswith(f"{p}[")]:
            del out[key]
        # the bare parameter name, when the witness carries one, is a
        # scalar stand-in the list replaces
        out.pop(p, None)
        if not entries:
            continue
        index_names = {n for text in entries
                       for n in _re.findall(r"[A-Za-z_]\w*", text)}
        lengths = [witness[n] for n in sorted(index_names)
                   if isinstance(witness.get(n), (int, float))
                   and float(witness[n]).is_integer() and witness[n] >= 1]
        env = {n: int(witness[n]) for n in index_names
               if isinstance(witness.get(n), (int, float))
               and float(witness[n]).is_integer()}
        concrete, filler = {}, None
        for text, value in entries.items():
            try:
                idx = eval(compile(text, "<index>", "eval"),
                           {"__builtins__": {}}, dict(env))
            except Exception:
                filler = value if filler is None else filler
                continue
            if isinstance(idx, int):
                concrete[idx] = value
        if lengths:
            n = int(lengths[0])
        elif concrete and all(i >= 0 for i in concrete):
            n = max(concrete) + 1
        else:
            continue
        seq = [filler if filler is not None else 0.0] * n
        for idx, value in concrete.items():
            if -n <= idx < n:
                seq[idx] = value
        out[p] = seq
    return out



def _allowed_miss_words(deps, point) -> str:
    """Intent:
        How the executed code passes at `point` on the probe route, in
        words: `the executed code misses the relation there by M, within
        the allowance A the probe route gives the computation`, M and A
        the float miss and allowance measured there
        (`evaluate.last_precision`); without the measurement, the same
        without the numbers.
    """
    measured = None
    try:
        if deps["evaluate"](point) is True:
            measured = deps["evaluate"].last_precision()
    except Exception:
        measured = None
    if measured is None:
        return ("the executed code passes there within the allowance the "
                "probe route gives the computation")
    from ._allowance import allowance_text
    miss, allowed = measured
    return (f"the executed code misses the relation there by "
            f"{allowance_text(miss)}, within the allowance "
            f"({allowance_text(allowed)}) the probe route gives the "
            f"computation")


def _exact_witness_violation(cj, fn, facts, cj_domain, bound_funcs, assum,
                             proof, seq_names, found: "list | None" = None,
                             reading: str = "executed values",
                             disagreed: "list | None" = None):
    """Intent:
        `(point, compared)`: `point` is the point derive named as its
        witness when the claim there, decided exactly, is false, else
        None; `compared` is whether the claim was decided there and
        held. `reading` names how the claim is decided
        (`_exact_reading`): `executed values`, the values the real code
        returned compared with none of the default allowance, or
        `mathematics`, the function run on the point's exact values.
        Applies to a closed ordering (`<=`/`>=`), an equality (`==`) and
        `~=`; no comparison happens when the claim is another relation
        or derive's witness lies outside the domain. A declared bare
        tolerance binds the computation line only, so the relation is
        compared exactly whatever it declares. `found`, when
        given, receives the record of a violation (the reading, the
        point's exact and computed sides). `disagreed`, when given,
        receives a sentence for each point where the float run and the
        exact reading of the `mathematics` reading disagree.

    Notes:
        `~=` is `abs(lhs - rhs) <= ε`, compared exactly as that ordering
        (ε the 1e-9 default). A coordinate derive's witness leaves free
        (the difference does not depend on it, and a witness naming
        none leaves every coordinate free) is drawn from its declared
        bound with a fixed seed, a few draws at most, until one shows
        the violation; a witness that fixes every coordinate is decided
        at that one point.
    """
    import random
    from . import corroboration as C
    if cj.relation == "~=" and cj.tolerance is None and cj.rhs:
        from dataclasses import replace
        cj = replace(cj, lhs=f"abs(({cj.lhs}) - ({cj.rhs}))", relation="<=",
                     rhs="ε")
    if cj.relation not in ("<=", ">=", "=="):
        return None, False
    deps = _point_evaluator(cj, fn, facts, cj_domain, bound_funcs, assum,
                            sequences=True, exact=True)
    if deps is None:
        return None, False
    seeds = C._seed_points(_sequence_witness(proof.witness, seq_names),
                           deps["names"])
    named = seeds[0] if seeds else {}
    missing = [n for n in deps["names"] if n not in named]
    rng = random.Random(0)
    compared = False
    for _ in range(8 if missing else 1):
        point = {**named, **{n: deps["sample"](n, rng) for n in missing}}
        if not deps["admits"](point):
            continue
        held, record, disagreement = _exact_reading(cj, deps, cj_domain,
                                                    point, reading)
        if disagreement is not None and disagreed is not None:
            disagreed.append(disagreement)
        if held is False:
            if found is not None:
                found.append(record)
            return point, True
        if held is True:
            compared = True
            if not missing:
                break
    return None, compared


def _exact_reading(cj, deps, cj_domain, point, reading: str) -> tuple:
    """Intent:
        `(holds, record, disagreement)`: the claim at `point` decided
        exactly, by `reading`. `executed values`: the values the real
        code returned, compared with none of the default allowance (the
        evaluator was built with `exact`). `mathematics`: two
        independent readings of the point, the code's float run
        (`evaluate`, compared as for `executed values`) and the exact
        reading, each coordinate read as written, the function run on
        those exact values (`evaluate.exact_as_written`) under the fast
        wall-clock cap, the sides compared by
        `conjecture._exact_relation`. Both run at every point, the float
        run first; the exact reading decides, and is None where a side
        has no exact value or a coordinate as written lies outside its
        bound. A float run with no value leaves the exact reading to
        decide. `record` holds the reading and the two sides, as decided
        (`exact`) and as the float computation gave them (`computed`).
        `disagreement` is a sentence for the note where both readings
        decide and differ, else None. `(None, None, None)` when the
        reading does not decide.
    """
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .conjecture import _exact_relation
    evaluate = deps["evaluate"]
    if reading == "executed values":
        held = evaluate(point)
        sides = computed = evaluate.sides()
        if held is None:
            return None, None, None
        return held, {"reading": reading,
                      "exact": _sides_text(sides, exact=False),
                      "computed": _sides_text(computed, exact=False)}, None
    float_held = evaluate(point)
    computed = evaluate.sides()
    held = sides = None
    if _written_inside(cj_domain, point):
        try:
            sides = _with_timeout(
                lambda: evaluate.exact_as_written(point),
                FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            sides = None
        if sides is not None:
            try:
                held = _exact_relation(cj, sides[0], sides[1])
            except (TypeError, ValueError, ArithmeticError):
                held = None
    if held is None:
        return None, None, None
    record = {"reading": reading,
              "exact": _sides_text(sides, exact=True),
              "computed": _sides_text(computed, exact=False)}
    disagreement = None
    if float_held is not None and float_held != held:
        float_word, exact_word = (("holds", "makes the claim false")
                                  if float_held else
                                  ("makes the claim false", "holds"))
        disagreement = (
            f"the two readings of derive's witness disagree: the code's "
            f"float run {float_word} there compared exactly "
            f"({record['computed']}), the exact reading {exact_word} "
            f"({record['exact']})")
    return held, record, disagreement


def _sides_text(sides, exact: bool) -> str:
    """Two claim sides as text, `a vs b`: exact values as integers or
    ratios, float values with every digit they hold."""
    from .probing import _fmt_coordinate, _fmt_value
    if sides is None:
        return ""

    def shown(v):
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(shown(u) for u in v) + "]"
        if exact and not isinstance(v, float):
            return str(v)
        return _fmt_coordinate(v) if isinstance(v, float) else _fmt_value(v)
    return f"{shown(sides[0])} vs {shown(sides[1])}"


def _written_inside(cj_domain, point) -> bool:
    """Intent:
        Whether every float coordinate of `point`, read as written (the
        decimal it reads back as), lies in its declared bound, element
        by element for a sequence. A bound that is not a union of
        intervals is not checked here: the point's own admission
        decided it.
    """
    import math
    from fractions import Fraction

    from ._exact_witness import Undecided, in_bound
    for name, value in point.items():
        bound = cj_domain.get(name)
        if bound is None:
            continue
        values = (list(value) if isinstance(value, (list, tuple))
                  else value.ravel().tolist() if hasattr(value, "ravel")
                  else [value])
        for v in values:
            if not isinstance(v, float) or not math.isfinite(v):
                continue
            try:
                if not in_bound(Fraction(repr(v)), bound):
                    return False
            except Undecided:
                continue
    return True


def _returned_calls(calls, facts) -> list:
    """`(value, {param: argument})` for each call of f that returned, from
    `(kind, outcome, args, kwargs)` records."""
    out = []
    for kind, value, args, kwargs in calls or ():
        if kind != "returned":
            continue
        point = dict(zip(list(facts.params), args))
        point.update(kwargs or {})
        out.append((value, point))
    return out


def _capped_exact(exact_at, point):
    """`exact_at(point)` under the fast wall-clock cap, None on the cap."""
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    try:
        return _with_timeout(lambda: exact_at(point), FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None


def _certified_point_witness(cj, deps, proof, cj_domain) -> "str | None":
    """Intent:
        The witness text when derive's witness, read as exact numbers
        (`_exact_witness.exact_number`: a rational, or an algebraic
        number with a verified isolating interval), lies in the claim's
        domain and the code run on those numbers makes the claim false,
        decided by the exact sign of the sides' difference; else None.
        Independent of the solver that found the witness: only the
        witness's value is taken from it.
    """
    from ._exact_witness import (Undecided, exact_number, in_bound,
                                 relation_fails)
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    witness = proof.witness or {}
    if cj.relation not in ("==", "!=", "<=", ">=", "<", ">") \
            or cj.tolerance is not None:
        return None
    names = list(deps["names"])
    if not names or any(n not in witness for n in names):
        return None

    def check():
        point = {}
        for n in names:
            value = exact_number(witness[n], FAST_TIMEOUT_SECONDS)
            bound = cj_domain.get(n)
            if bound is not None and not in_bound(value, bound):
                return None
            point[n] = value
        exact_at = getattr(deps["evaluate"], "exact_at", None)
        if exact_at is None:
            return None
        sides = exact_at(point)
        if sides is None or not relation_fails(sides[0], sides[1],
                                               cj.relation):
            return None
        return ", ".join(f"{n} = {witness[n]}" for n in names)
    try:
        return _with_timeout(check, FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    except (Undecided, ArithmeticError, TypeError, ValueError):
        return None


def _exact_witness_found(falsified, deps, fn, facts, point, record,
                         named: bool = True) -> dict:
    """Intent:
        Mark `falsified` reproduced at `point`, a witness the claim is
        false at exactly, and return its `mathema.exact_witness` record:
        `record` (the reading and the sides) with the point as `at` (a
        claim with no coordinate named by its own calls, written as
        calls when `named` is False) and
        `computation`, the float computation there judged within its
        allowance as the probe route judges it (`holds within its
        allowance`, `fails past its allowance`, or `undecided`). The
        counterexample becomes the point.
    """
    pt = _fmt_point(point, deps["names"])
    computation = deps["evaluate"](point)
    if not pt and deps["evaluate"].calls():
        # a claim with no coordinate is witnessed by its own calls
        from ._brute_force import _ground_witness
        pt = _ground_witness(fn, facts, deps["evaluate"].calls(),
                             named=named)
    record = {"at": pt, **record, "computation": (
        "holds within its allowance" if computation is True else
        "fails past its allowance" if computation is False else
        "undecided")}
    falsified.meta = {**(falsified.meta or {}),
                      "mathema.corroboration": "reproduced",
                      "mathema.exact_witness": record}
    falsified.counterexample = pt or falsified.counterexample
    if falsified.stratum is None:
        falsified.stratum = {"mathematics": "unsound",
                             "blame": "claim", "witness": pt}
    return record


def _exact_argument(text: str):
    """A witness coordinate given as text (`3/10`, `sqrt(2)`, `pi/2`) as
    the exact number an exact run takes: a `Fraction` for a rational, a
    sympy number otherwise. Raises `ValueError` for a text that is not
    a real number."""
    from fractions import Fraction

    from ._number_text import read_number
    value = read_number(text)
    if value.is_Rational:
        return Fraction(int(value.p), int(value.q))
    if value.is_number and value.is_real and value.is_finite:
        return value
    raise ValueError(f"{text} is not a real number")


#: the named exceptions an exact run may raise as a divisor or a
#: domain failure when the certificate names no function of its own
_NO_VALUE_FAILURES = ("ZeroDivisionError", "ValueError", "ArithmeticError",
                      "OverflowError")


def _exact_run_outcome(fn, facts, values: dict, expected) -> tuple:
    """Intent:
        `(outcome, words)` for one run of `fn` on the exact `values`
        (`_exact_body.exact_run`): `reproduced` when it raises the
        failure `expected` names (a class name, `no value`, or None for
        any), or has no value there; `not reproduced` when it returns,
        or raises another exception; `cannot run` when the body cannot
        be read exactly or the run does not finish in time.
    """
    from ._exact_body import NoExactValue, NotExact, exact_run
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .probing import call_arguments
    from .symbolic._partiality import NO_VALUE
    args, kwargs = call_arguments(fn, facts.params, values)
    no_value = expected in (None, NO_VALUE)
    try:
        value = _with_timeout(lambda: exact_run(fn, *args, **kwargs),
                              FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return "cannot run", "the exact run did not finish in time"
    except NoExactValue as exc:
        if no_value or expected in _NO_VALUE_FAILURES:
            return "reproduced", f"the function has no value there ({exc})"
        return "not reproduced", f"the function has no value there ({exc})"
    except NotExact as exc:
        return "cannot run", f"the function cannot be run exactly: {exc}"
    except (Exception, SystemExit) as exc:
        named = {c.__name__ for c in type(exc).__mro__}
        if no_value or expected in named:
            return "reproduced", f"the function raises {type(exc).__name__}"
        return "not reproduced", (f"the function raises {type(exc).__name__} "
                                  f"where the certificate names {expected}")
    shown = repr(value)
    if len(shown) > 60:
        shown = shown[:57] + "..."
    return "not reproduced", f"the function returns {shown}"


def _certified_exact_run(proof, fn, facts, cj_domain) -> tuple:
    """Intent:
        `(outcome, words)`: whether the function, run on the exact
        values of the witness a certified disproof names, fails as its
        certificate says. The witness is `mathema.witness_point`
        (`{parameter: exact value as text}`) and the failure
        `mathema.witness_raises` (a class name, `no value`, or absent
        for any failure). `outcome` is `reproduced`, `not reproduced`
        or `cannot run`, `words` says what the run did.

    Notes:
        A parameter the witness leaves out is drawn inside its declared
        bound from a fixed seed, up to eight draws, each read as the
        exact binary value of the float drawn; the disproof is
        reproduced when any draw fails as named. The function's own body
        is read exactly (`_exact_body`): literals as written, `math`
        functions exact, every decision on the exact values.
    """
    import random
    from fractions import Fraction
    point = proof.meta.get("mathema.witness_point")
    if not point:
        return "cannot run", "the certified witness names no exact point"
    try:
        exact = {name: _exact_argument(text) for name, text in point.items()}
    except Exception as exc:
        return "cannot run", f"the witness cannot be read exactly: {exc}"
    expected = proof.meta.get("mathema.witness_raises")
    missing = [p for p in facts.params if p not in exact]
    rng = random.Random(0)
    results: list = []
    for _ in range(8 if missing else 1):
        values = dict(exact)
        if missing:
            from .claim_families import _synth_other_params
            drawn = _synth_other_params(fn, facts, next(iter(exact)),
                                        cj_domain or {}, rng)
            for name, value in zip(facts.params, drawn):
                if name not in exact:
                    values[name] = (Fraction(value)
                                    if isinstance(value, float) else value)
        result = _exact_run_outcome(fn, facts, values, expected)
        if result[0] == "reproduced":
            return result
        results.append(result)
    for wanted in ("not reproduced", "cannot run"):
        for result in results:
            if result[0] == wanted:
                return result
    return "cannot run", "no run was made"


def _corroboration_gate(falsified, proof, cj, fn, facts, cj_domain,
                        bound_funcs, assum=()):
    """Intent:
        Only trust a derive `disproven` once a concrete in-domain
        counterexample reproduces the failure against the REAL
        function, seeded by the proof's own witness. Reproduced ->
        `falsified` (meta corroboration=reproduced; route
        probe:semi_analytical when the analytical seed guided it). Not
        reproduced -> verdict `unknown` with the uncorroborated flag:
        a symbolic disproof nothing reproduces means an engine bug
        somewhere (a corrupted residual, an off-surface search), so the
        record must neither assert the falsification nor hide that it
        was claimed. A disproof whose witness is already an executed
        call to the real function (a raise-region disproof ran the call
        and saw it raise) stands as it is.

    Notes:
        The search compares with the claim's tolerance, or the 1e-9
        default. For a closed ordering, an equality `==` or `~=` with no
        declared tolerance, a search that reproduces nothing is followed
        by an exact comparison at derive's own witness, its free
        coordinates drawn (`_exact_witness_violation`): first on the
        values the code returned, then (after the certified witness) on
        the mathematics, the function run on the point's exact values. A
        violation there, however small, is `falsified` with that
        witness, and `mathema.exact_witness` records the reading, both
        sides exactly and as computed, and whether the float
        computation holds there within its allowance.
    """
    certificate = proof.meta.get("mathema.witness_certified")
    if certificate and falsified.counterexample:
        # the guard holds in the domain by certified interval arithmetic
        # while every float call returns: the mathematics is false, the
        # computation holds, and it stands once the function run on the
        # witness's exact values fails there too
        outcome, words = _certified_exact_run(proof, fn, facts, cj_domain)
        if outcome == "reproduced":
            falsified.meta = {**(falsified.meta or {}),
                              "mathema.corroboration": "certified",
                              "mathema.witness_exact_run": outcome}
            falsified.note = (
                f"{falsified.note}; {certificate}, while every float call "
                f"there returns a value, and on the exact values {words}"
            ).lstrip("; ")
            return falsified
        result = _corroborate_by_execution(
            falsified, proof, cj, fn, facts, cj_domain, bound_funcs, assum)
        result.meta = {**(result.meta or {}),
                       "mathema.witness_exact_run": outcome}
        if result.verdict == "unknown":
            result.note = (f"{result.note}; {certificate}, but a run of the "
                           f"function on the exact values does not "
                           f"reproduce it: {words}").lstrip("; ")
        return result
    return _corroborate_by_execution(
        falsified, proof, cj, fn, facts, cj_domain, bound_funcs, assum)


def _failing_at_the_written_end(cj, fn, facts, assum, points: list):
    """Intent:
        The first of `points`, each a double past a written end of the
        claim's domain, whose decimal reading (`repr`, the number the
        mathematics reads it as) lies inside the domain as written and
        where the claim is false read exactly (`_exact_claim_at`): the
        claim fails at the end as written. None when none is.
    """
    from fractions import Fraction

    from ._exact_witness import Undecided, in_bound
    for point in points:
        try:
            inside = all(
                not isinstance(v, float) or v != v or abs(v) == float("inf")
                or in_bound(Fraction(repr(v)), (cj.domain or {}).get(name))
                for name, v in point.items() if name in (cj.domain or {}))
        except (Undecided, Exception):
            inside = False
        if inside and _exact_claim_at(cj, fn, facts, point, assum) is False:
            return point
    return None


def _corroborate_by_execution(falsified, proof, cj, fn, facts, cj_domain,
                              bound_funcs, assum=()):
    """Intent:
        The rest of `_corroboration_gate`: a disproof with no certified
        witness stands as `falsified` when an executed counterexample, or
        an exact comparison at derive's witness, reproduces it; else its
        verdict is `unknown` with the uncorroborated flag.
    """
    from . import corroboration as C
    if proof.meta.get("mathema.witness_executed") and falsified.counterexample:
        # no stratum: a raise at the witness is the contract or the
        # mathematics talking, which the probe route leaves unclassified
        # too (conjecture._machine_failure_stratum). A float64 witness no
        # child process could re-run stands uncorroborated, as marked
        if not proof.meta.get("mathema.not_reproduced"):
            falsified.meta = {**(falsified.meta or {}),
                              "mathema.corroboration": "reproduced"}
        return falsified
    deps = _point_evaluator(cj, fn, facts, cj_domain, bound_funcs, assum,
                            sequences=True)
    if deps is None:
        # a claim with no point evaluation against the function (a
        # calculus form d/lim/integrate, a law that won't compile, a
        # bundled parameter) can't produce an executed witness, and a
        # falsification needs one: the verdict is unknown, flagged
        # uncorroborated like any other disproof nothing reproduced
        falsified.verdict = "unknown"
        falsified.meta = {**(falsified.meta or {}),
                          "mathema.corroboration": "uncorroborated",
                          "mathema.corroboration_unexecutable": True}
        falsified.counterexample = None
        falsified.note = (
            f"{falsified.note}; derive found this claim false, but there "
            f"is no single input to run it at, so no run of the code "
            f"confirms it; a falsification needs one, so the verdict "
            f"stays unknown").lstrip("; ")
        return falsified
    seq_names = [n for n in deps["names"]
                 if facts.param_kinds.get(n) in SEQUENCE_KINDS]
    from .conjecture import _inside_as_written

    past_the_end: list = []

    def admits(point) -> bool:
        # a witness of the mathematics lies inside the ends as written;
        # a double past a written end is judged at that end below
        if not deps["admits"](point):
            return False
        if _inside_as_written(cj, point):
            return True
        if len(past_the_end) < 16 and point not in past_the_end:
            past_the_end.append(dict(point))
        return False
    result = C.corroborate_disproof(deps["evaluate"], deps["names"],
                                    sample=deps["sample"], admits=admits,
                                    witness=_sequence_witness(proof.witness,
                                                              seq_names))
    if result.point is None:
        at_end = _failing_at_the_written_end(cj, fn, facts, assum,
                                             past_the_end)
        if at_end is not None:
            result.point = at_end
    if result.point is not None:
        falsified.meta = {**(falsified.meta or {}),
                          "mathema.corroboration": "reproduced"}
        pt = _fmt_point(result.point, deps["names"])
        named = bool(pt)
        if not named:
            # a claim with no coordinate is witnessed by its own calls,
            # which carry what failed there
            from ._brute_force import call_witness
            pt = call_witness(fn, facts, deps, result.point,
                              named=not cj.domain) or ""
        falsified.counterexample = pt or falsified.counterexample
        detail = deps["probe_finite"](result.point) if named else None
        if pt and isinstance(detail, str) and \
                detail.startswith("the claim's own"):
            # the witness carries why the claim fails there: its own
            # side has no value (no real value, or an expression of it
            # raising, named first)
            reason = (detail if "no real value" in detail else
                      f"{detail}, so the claim's own side has no real "
                      f"value here")
            falsified.counterexample = (
                f"{pt}: {reason}; narrow the claim's domain to where every "
                f"side of it is real")
        elif pt and isinstance(detail, str) and \
                detail.startswith("the computation returns None"):
            # the witness says what the code gave back: an absence
            falsified.counterexample = f"{pt}: {detail}"
        if falsified.stratum is None:
            # a symbolic disproof plus a reproduced executed witness is
            # the evidence bar for indicting the mathematics itself
            falsified.stratum = {"mathematics": "unsound",
                                 "blame": "claim", "witness": pt}
        if result.seeded and \
                proof.meta.get("mathema.derive_route") != "brute_force":
            # a seeded reproduction means the analytical witness guided
            # an empirical search, so the route names that. The one
            # mechanism this is wrong for is the exhaustive sweep: its
            # witness is not a seed, it is an executed call to the real
            # function at a point the domain admits, so the gate has
            # nothing to add and relabelling it would report weaker
            # evidence than was actually obtained.
            falsified.route = "probe:semi_analytical"
        return falsified
    found: list = []
    exact_point, compared = _exact_witness_violation(
        cj, fn, facts, cj_domain, bound_funcs, assum, proof, seq_names,
        found=found)
    if isinstance(exact_point, dict) and not _inside_as_written(cj, exact_point):
        # a double past a written end is no witness of the mathematics
        exact_point = None
    if exact_point is not None:
        _exact_witness_found(falsified, deps, fn, facts, exact_point, found[0],
                             named=not cj.domain)
        falsified.note = (
            f"{falsified.note}; reproduced exactly at derive's witness: "
            f"{_allowed_miss_words(deps, exact_point)}, and compared "
            f"exactly it fails").lstrip("; ")
        return falsified
    certified = (_certified_point_witness(cj, deps, proof, cj_domain)
                 if not assum else None)
    if certified is not None:
        falsified.meta = {**(falsified.meta or {}),
                          "mathema.corroboration": "reproduced"}
        falsified.counterexample = certified
        if falsified.stratum is None:
            falsified.stratum = {"mathematics": "unsound",
                                 "blame": "claim", "witness": certified}
        falsified.note = (
            f"{falsified.note}; reproduced exactly at derive's witness: the "
            f"code, run on the witness's exact value, makes the claim false "
            f"there, while every float draw passes (the computation holds "
            f"within its tolerance)").lstrip("; ")
        return falsified
    found = []
    disagreed: list = []
    exact_point, _held = _exact_witness_violation(
        cj, fn, facts, cj_domain, bound_funcs, assum, proof, seq_names,
        found=found, reading="mathematics", disagreed=disagreed)
    disagreement_text = f"; {disagreed[-1]}" if disagreed else ""
    if exact_point is not None:
        record = _exact_witness_found(falsified, deps, fn, facts, exact_point,
                                      found[0], named=not cj.domain)
        pt = record["at"]
        if pt:
            falsified.counterexample = (
                f"{pt}: {record['computed']}, false here in exact arithmetic "
                f"({record['exact']})")
        falsified.note = (
            f"{falsified.note}; reproduced exactly at derive's witness: the "
            f"code, run on the point's exact values, makes the claim false "
            f"there ({record['exact']})"
            + (", while the float computation agrees within its allowance"
               if record["computation"] == "holds within its allowance"
               else "") + disagreement_text).lstrip("; ")
        return falsified
    falsified.verdict = "unknown"
    falsified.meta = {**(falsified.meta or {}),
                      "mathema.corroboration": "uncorroborated"}
    falsified.counterexample = None
    if compared and proof.meta.get("mathema.exact_disproof"):
        # derive's difference is exactly nonzero at the witness, and the
        # code, executed there and compared exactly, agrees with the
        # claim: floating point rounded the difference away
        falsified.meta["mathema.corroboration_reason"] = \
            C.EXACT_ARITHMETIC_ONLY
        falsified.note = (
            f"{falsified.note}; derive found this claim false, but "
            f"{C.EXACT_ARITHMETIC_ONLY_NOTE} (run at derive's "
            f"counterexample, the two sides come out equal), so the "
            f"verdict stays unknown{disagreement_text}").lstrip("; ")
        return falsified
    falsified.note = (
        f"{falsified.note}; derive found this claim false, but no run of "
        f"the code inside the domain reproduced it ({result.checked} points "
        f"checked); a disproof nothing reproduces is probably a mathema "
        f"bug worth reporting, so the verdict stays unknown"
        f"{disagreement_text}")
    return falsified


def companion_name(parent_name: str, descriptor: str = "float") -> str:
    """The name of a claim's computation companion: `<parent
    name>[float]`, or `<parent name>[complex]` for a claim over C,
    with any runtime type after it (`<parent name>[float,
    pandas.Series]`)."""
    return f"{parent_name}[{descriptor}]"


def companion_representation(cj_domain: "dict | None",
                             facts=None) -> tuple:
    """Intent:
        The number representation a claim's companion computes in,
        as `(descriptor, representation, its name)`: complex128
        (`("complex", PY_COMPLEX128, "complex128")`) when the claim's
        domain binds a coordinate in C, else float64 (`("float",
        PY_FLOAT64, "float64")`). The descriptor goes on to name each
        runtime type other than a list that a parameter of `facts` is
        realised as (`"float, pandas.Series"`).
    """
    from .probing import _bound_is_complex
    from .representations import PY_COMPLEX128, PY_FLOAT64
    from .runtime_types import descriptor_names
    runtime = "".join(f", {name}" for name in descriptor_names(facts))
    if any(_bound_is_complex(b) for b in (cj_domain or {}).values()):
        return "complex" + runtime, PY_COMPLEX128, "complex128"
    return "float" + runtime, PY_FLOAT64, "float64"


def companion_descriptor(name: str) -> tuple[str, ...]:
    """The computation descriptor a companion's name carries in its
    last bracket, one entry per comma-separated item: `law[float]`
    gives `("float",)`, and a descriptor naming more of the computation
    (`law[float, cpython3.12]`) gives each part. A name with no
    trailing bracket gives `()`.

    Only a companion row's name holds a descriptor; whether a row is a
    companion is read from its meta (`mathema.companion_of`), since a
    parameter target (`is_overflow_safe[x]`) or a conjunct index has
    the same shape.
    """
    if not name.endswith("]") or "[" not in name:
        return ()
    inside = name[name.rindex("[") + 1:-1]
    return tuple(part.strip() for part in inside.split(",") if part.strip())


def _listed_points(names, cj_domain) -> "list | None":
    """Every point of a claim whose coordinates all range over finite
    sets, each listed missing value realised as the value it stands for;
    None when a coordinate is not a finite set."""
    import itertools

    from .domain import (_as_domain, _is_enumerated, _member_sort_key, is_sentinel,
                         realise_sentinel)
    values = []
    for n in names:
        bound = (cj_domain or {}).get(n)
        if bound is None:
            return None
        dom = _as_domain(bound)
        if not _is_enumerated(dom) or dom.dims:
            return None
        members = sorted({v for piece in dom.pieces for v in piece},
                         key=_member_sort_key)
        realised = []
        for v in members:
            realised += realise_sentinel(v) if is_sentinel(v) else [v]
        values.append(realised)
    return [dict(zip(names, combo)) for combo in itertools.product(*values)]


def _listed_words(points, names) -> str:
    """`both listed points, 0.25 and None`, `the only listed point,
    0.25`, `the 3 listed points, 1, 2 and 3`."""
    from ._missing_words import point_shown, value_shown
    shown = [value_shown(pt[names[0]]) if len(names) == 1 else point_shown(pt)
             for pt in points]
    if len(shown) == 1:
        return f"the only listed point, {shown[0]}"
    listing = _and_words(", ".join(shown))
    if len(shown) == 2:
        return f"both listed points, {listing}"
    return f"the {len(shown)} listed points, {listing}"


def _and_words(words: str) -> str:
    """`None, nan` as `None and nan`, a list of words said aloud."""
    parts = [w.strip() for w in words.split(",") if w.strip()]
    if len(parts) <= 1:
        return words
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _reach_text(names, cj_domain, resolved, reach) -> str:
    """Intent:
        How far the float companion ran along the claim's unbounded
        directions, in words, or an empty string when every coordinate
        is bounded (P8). `resolved` is the claim's resolved
        pseudo-infinity, stated as its `let` binding; without one the
        directions ran to the number representation's reach.
    """
    from .domain import unbounded_directions
    unbounded = unbounded_directions(names, cj_domain)
    if not unbounded:
        return ""
    who = ", ".join(unbounded)
    if resolved is not None:
        return f"unbounded directions ({who}) run to {resolved.render()}"
    return (f"unbounded directions ({who}) run to magnitude "
            f"{reach[1]:g}, sampled log-uniformly (no |inf| declared)")


def _same_no_value(lv, rv) -> bool:
    """Intent:
        Whether two sides that have no value agree: only when both are
        the same infinity (`probing.same_infinity`), one extended-real
        point. A NaN never agrees, not even with another NaN, and an
        infinity never agrees with a value or the opposite infinity.
    """
    from .probing import same_infinity
    return same_infinity(lv, rv)


def _both_undefined(lv, rv) -> bool:
    """Whether both compared sides are a scalar nan: no value on either
    side."""
    return all(isinstance(v, (float, complex)) and v != v for v in (lv, rv))


def _infinite_arguments(args, kwargs) -> bool:
    """Whether a call's arguments hold an infinity and no nan or missing
    value."""
    from .domain import is_missing
    from .probing import holds_inf, holds_nan
    values = (*args, *kwargs.values())
    return (any(holds_inf(v) for v in values)
            and not any(is_missing(v) or holds_nan(v) for v in values))


def _finite_arguments(args, kwargs) -> bool:
    """Whether every argument of a call is a finite, non-missing value
    (a number, or a list or tuple of them); a non-numeric argument
    counts as finite."""
    from .domain import is_missing
    from .probing import holds_inf, holds_nan
    return not any(is_missing(v) or holds_nan(v) or holds_inf(v)
                   for v in (*args, *kwargs.values()))


def _exact_claim_at(cj, fn, facts, point: dict, assum) -> "bool | None":
    """Intent:
        Whether the claim holds at one executed point in exact
        arithmetic: the derive route run over the domain pinned to that
        point, each coordinate the decimal reading of the float that
        was executed (`repr`, as a declared bound is read). True or False when it decides, None when it
        does not (a sequence or non-numeric coordinate, a bound
        function, a claim with no relation, an undecided or timed-out
        attempt).
    """
    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .symbolic import try_prove
    if cj.funcs or cj.relation not in ("==", "!=", "<=", ">=", "<", ">") \
            or cj.tolerance is not None:
        return None
    pinned: dict = {}
    for name, value in point.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or value != value or value in (float("inf"), float("-inf")):
            return None
        # the decimal reading of the executed float, the same reading
        # the derive route gives a declared bound, so a domain corner
        # pins to the corner the proof quantified over
        exact = sympy.Rational(repr(float(value))) \
            if isinstance(value, float) else sympy.Integer(value)
        pinned[name] = (exact, exact)
    try:
        result = _with_timeout(
            lambda: try_prove(fn, facts, cj.lhs, cj.rhs or "0", cj.relation,
                              domain=pinned,
                              assumption=[tuple(a) for a in assum or ()]
                              or None),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    except Exception:
        return None
    if result.status == "proven":
        return True
    if result.status == "disproven":
        return False
    return None


#: the wall-clock seconds a computation line may spend executing every
#: point of a finite domain, judged from a timed estimate of one call and
#: scaled with the trials the caller asked for
_SWEEP_SECONDS = 1.0
#: the trials a computation line makes over a finite domain too large or
#: too slow to sweep: its discontinuities first, then a seeded sample
_PARTIAL_POINTS = 2000


class _FinitePlan:
    """The points a computation line runs over a finite domain and the
    coverage its note states."""

    def __init__(self, points, sampled, coverage):
        self.points, self.sampled, self.coverage = points, sampled, coverage

    @property
    def targeted(self) -> bool:
        return bool(self.coverage.at_discontinuities)


def _finite_plan(cj, fn, facts, deps, cj_domain, corners, admits,
                 scale: float = 1.0):
    """Intent:
        The computation line's plan over a finite domain, or None when
        some parameter's domain is not finite: every admitted point
        when a timed estimate of one call fits `_SWEEP_SECONDS` (times
        `scale`); otherwise the corners, every point at a
        discontinuity (`_discontinuities`), then a seeded sample up to
        `_PARTIAL_POINTS` (times `scale`).
    """
    import time

    from . import _discontinuities as D
    from ._brute_force import BRUTE_FORCE_POINT_BUDGET, _sweep_grid
    names = list(deps["names"])
    grid = _sweep_grid(names, cj_domain, BRUTE_FORCE_POINT_BUDGET)
    if grid is None or not grid:
        return None
    points = [pt for pt in D.grid_points(names, grid) if admits(pt)]
    if not points:
        return None
    trial = points[::max(1, len(points) // 5)][:5]
    started = time.perf_counter()
    for pt in trial:
        try:
            deps["probe_finite"](pt)
        except Exception:
            pass
    per_call = (time.perf_counter() - started) / max(1, len(trial))
    asked = getattr(cj, "trials", None)
    if (asked is not None and len(points) <= asked) or \
            per_call * len(points) <= _SWEEP_SECONDS * scale:
        # the claim's own trials cover the domain, or the timed estimate
        # fits the budget: every point
        return _FinitePlan(points, 0, D.Coverage(total=len(points), full=True))
    found = D.discontinuities(cj, fn, facts)
    hits = D.on_grid(found, points)
    chosen = list(corners) + hits
    sampled = max(0, int(_PARTIAL_POINTS * scale) - len(chosen))
    return _FinitePlan(chosen, sampled, D.Coverage(
        total=len(points), at_discontinuities=len(hits),
        discontinuity_words=D.words_of(found), edge_cases=len(corners),
        random=sampled))


def _interval_discontinuities(cj, fn, facts, deps, cj_domain, corners):
    """Intent:
        `(points, coverage)` for a domain that is not finite: the points
        at a discontinuity of a single-parameter argument over that
        parameter's interval (each with its float neighbours), the
        other coordinates at the first corner; `([], None)` when there
        are none.
    """
    from . import _discontinuities as D
    from .domain import Interval
    found = D.discontinuities(cj, fn, facts)
    if not found or not corners:
        return [], None
    points: list = []
    skipped = 0
    for name in deps["names"]:
        bound = cj_domain.get(name)
        pieces = getattr(bound, "pieces", None) or (
            (bound,) if isinstance(bound, tuple) else ())
        for piece in pieces:
            if not (isinstance(piece, (tuple, Interval))
                    and not isinstance(piece, frozenset) and len(piece) == 2):
                continue
            try:
                lo, hi = float(piece[0]), float(piece[1])
            except (TypeError, ValueError):
                continue
            values, more = D.on_interval(found, name, lo, hi)
            skipped += more
            points += [{**corners[0], name: v} for v in values]
    if not points:
        return [], None
    return points, D.Coverage(at_discontinuities=len(points),
                              discontinuity_words=D.words_of(found),
                              edge_cases=len(corners), skipped=skipped)


#: how many drawn interior points the computation line in `Decimal` runs
#: beside its corners and edge values, when no budget is given
DECIMAL_DRAWS = 24


def _decimal_edge_values(bound) -> list:
    """Intent:
        The `Decimal` values a computation line in `Decimal` runs for one
        parameter beside its drawn points. Inside a finite interval
        `[lo, hi]` (computed at 80 digits): `lo`, `hi`, `lo + span/3`,
        `lo + span*2/7`, `-0`, and the midpoint plus `1E-60`. Over an
        unbounded direction: 1, 2, 3, 7, -1, `0.1`, `1/3` at 80 digits,
        `-0`, `1E-2000`, `1E+2000` and a value of 70 digits. A bound
        listing `Decimal` values gives those. Each is finite: a NaN or an
        infinity is no number of the claim's domain. The caller keeps
        only the values the claim's domain admits.
    """
    # the finite Decimal hard values of the probe's typed draws
    # (`runtime_types._hard_values` and `_hard_values_within`)
    import decimal
    D = decimal.Decimal
    if isinstance(bound, (list, set, frozenset)) or (
            isinstance(bound, tuple) and not hasattr(bound, "closed_lo")):
        listed = [v for v in bound if isinstance(v, D) and v.is_finite()]
        if listed:
            return listed
    ends = _written_ends(bound)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        if ends is not None:
            lo, hi = (D(e.numerator) / D(e.denominator) for e in ends)
            span = hi - lo
            return [lo, hi, lo + span / 3, lo + span * 2 / 7, D("-0"),
                    lo + span / 2 + D("1E-60")]
        return [D(1), D(2), D(3), D(7), D(-1), D("0.1"), D(1) / D(3), D("-0"),
                D("1E-2000"), D("1E+2000"), D("1." + "3" * 69)]


def _written_ends(bound) -> "tuple | None":
    """The ends of an interval bound as the exact rationals written
    (`domain.written_end`), an end recorded only as a double read as the
    decimal it prints as; None for a bound that is no interval or has an
    infinite end."""
    from fractions import Fraction
    if not (isinstance(bound, tuple) and len(bound) == 2):
        return None
    from .domain import written_end
    ends = []
    for at in (0, 1):
        exact = written_end(bound, at)
        if exact is None:
            try:
                exact = Fraction(repr(float(bound[at])))
            except (TypeError, ValueError, OverflowError):
                return None
        ends.append(exact)
    return tuple(ends)


def _decimal_within(bound, value) -> bool:
    """Whether a `Decimal` lies within an interval bound's ends as
    written, each end closed or open as the bound states; True for any
    other bound."""
    from fractions import Fraction
    ends = _written_ends(bound)
    if ends is None:
        return True
    v = Fraction(value)
    lo, hi = ends
    above = v >= lo if getattr(bound, "closed_lo", True) else v > lo
    below = v <= hi if getattr(bound, "closed_hi", True) else v < hi
    return above and below


def _decimal_companion(parent, cj, fn, facts, cj_domain, bound_funcs,
                       parameter_types=(frozenset(), frozenset()),
                       given=frozenset(),
                       assum=(), budget=None, excluded=None,
                       witness: "dict | None" = None
                       ) -> "Probe | str | None":  # :draft
    """Intent:
        The computation line in `Decimal` of a claim whose computation is
        in `Decimal` (`_decimal_reach.computes_in_decimal`):
        `<name>[decimal]`, the claim's relation run through the real
        code, a `Decimal` passed for each variable of the claim that
        names a parameter whose annotation admits one, each numeric
        variable whose parameter has no annotation, and each variable in
        `given` (a domain giving `Decimal` values); `parameter_types` is
        `(admitting, typed_otherwise)` (`_decimal_reach.parameter_types`),
        and a parameter typed otherwise is passed what it is drawn as. It runs at each such
        variable's edge values (`_decimal_edge_values`), then the
        domain's corners, then drawn interior points, each coordinate
        the `Decimal` a drawn number prints as, and only where it lies
        within the claim's interval ends as written (`_decimal_within`). A
        point where the executed relation fails, compared with no
        allowance beyond a declared tolerance, falsifies it with that
        point as a `Decimal` witness, whether or not a `Decimal`
        operation rounded there; a raise there falsifies it as well. A
        point with a NaN or an infinity among its coordinates is no point
        of the claim's domain and is not run, and a point whose sides have
        no value is classified, never judged. Otherwise it holds over the
        points it ran.

    Notes:
        None when the claim has no point evaluation against the code,
        and a `none (...)` text saying why when no variable of the claim
        takes a `Decimal`. `budget` bounds the drawn interior points (`DECIMAL_DRAWS` when
        not given); `excluded` is a predicate over points the claim's
        premises leave out; `witness`, when given, receives the point a
        falsification names under `"point"`.
    """
    import decimal
    import random
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    deps = _point_evaluator(cj, fn, facts, cj_domain, bound_funcs, assum,
                            exact_premises=True, decimal_line=True)
    if deps is None:
        return None
    names = list(deps["names"])
    kinds = getattr(facts, "param_kinds", None) or {}
    admitting, typed_otherwise = parameter_types
    decimal_params = frozenset(given) | frozenset(
        n for n in names if n in admitting or (
            n not in typed_otherwise
            and kinds.get(n, "scalar") in ("scalar", "unknown")))
    if not decimal_params:
        return ("none (no variable of the claim takes a Decimal: each is "
                "a parameter annotated with another type)")
    name = companion_name(parent.name, "decimal")
    D = decimal.Decimal

    def as_decimal(point: dict) -> dict:
        out = dict(point)
        for p in decimal_params:
            v = out.get(p)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            try:
                out[p] = D(repr(v)) if isinstance(v, float) else D(v)
            except (ValueError, ArithmeticError):
                continue
        return out

    def admitted(point: dict) -> bool:
        if any(isinstance(v, D) and not v.is_finite() for v in point.values()):
            return False
        if not all(_decimal_within(cj_domain.get(p), point[p])
                   for p in decimal_params if isinstance(point.get(p), D)):
            return False
        try:
            return bool(deps["admits"](point)) and (
                excluded is None or not excluded(point))
        except Exception:  # a point the domain cannot compare
            return False

    rng = random.Random(20260718)
    corners = [as_decimal(c) for c in deps["corners"]]
    base = corners[0] if corners else {}
    if not base:
        base = {n: deps["sample"](n, rng) for n in names}
    points: list = []
    for p in names:
        if p not in decimal_params:
            continue
        for v in _decimal_edge_values(cj_domain.get(p)):
            points.append({**as_decimal(base), p: v})
    points += corners
    draws = DECIMAL_DRAWS if budget is None else max(1, int(budget))
    for _ in range(draws):
        points.append(as_decimal({n: deps["sample"](n, rng) for n in names}))
    evaluate = deps["evaluate"]
    ran = 0
    rounded_at = 0
    unvalued = 0

    def sweep():
        nonlocal ran, rounded_at, unvalued
        for point in points:
            if not admitted(point):
                continue
            held = evaluate(point)
            if held is None:
                unvalued += 1
                continue
            ran += 1
            if evaluate.decimal_rounded() is not None:
                rounded_at += 1
            if held is False:
                return point
        return None
    try:
        failed = _with_timeout(sweep, FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return Probe(name, parent.statement, "unknown", route="probe", n=ran,
                     note=f"the Decimal computation of {parent.name}; the "
                          f"sweep hit the {FAST_TIMEOUT_SECONDS}s "
                          f"wall-clock cap",
                     meta={"mathema.timeout": "fast"})
    proven = str(parent.verdict or "").split(":", 1)[0] == "proven"
    standing = (f"{parent.name} is mathematically proven" if proven else
                f"{parent.name} holds on the probe's draws")
    passed = ", ".join(n for n in names if n in decimal_params)
    what = (f"the Decimal computation of {parent.name} ran at {ran} "
            f"point{'s' if ran != 1 else ''}, {passed} passed a Decimal")
    if rounded_at:
        what += (f"; a Decimal operation rounded at {rounded_at} of them, "
                 f"each judged by the value the code computed")
    if unvalued:
        what += (f"; {unvalued} point{'s' if unvalued != 1 else ''} with no "
                 f"value to compare not judged")
    if failed is not None:
        if witness is not None:
            witness["point"] = dict(failed)
        pt = ", ".join(f"{n} = {failed[n]!r}" for n in names if n in failed)
        rounded = evaluate.decimal_rounded()
        why = ("a Decimal operation rounded there, and the relation fails "
               "on the values the code computed" if rounded is not None
               else "the relation fails on the values the code computed, "
                    "or the code raised")
        return Probe(name, parent.statement, "falsified", route="probe",
                     n=ran, counterexample=pt, note=what,
                     sketch=f"{standing}, but its Decimal computation fails "
                            f"at {pt}: {why}",
                     stratum={**({"mathematics": "sound"} if proven else {}),
                              "blame": "implementation",
                              "cause": "implementation:numerical-instability",
                              "representation": "decimal", "witness": pt})
    if ran == 0:
        return Probe(name, parent.statement, "skipped", route="probe",
                     note=f"{what}; no in-domain point satisfied the "
                          f"claim's premises, so nothing was executed")
    return Probe(name, parent.statement, "holds", route="probe", n=ran,
                 note=what)


def _float_companion(parent, cj, fn, facts, cj_domain, bound_funcs,
                     assum=(), budget=None, missing=None,
                     holes=None, excluded=None,
                     witness: "dict | None" = None) -> "Probe | None":
    """Intent:
        The computation claim a derive proof spawns, or a probe that
        stood in for an undecided derive. `parent` is proven in exact
        arithmetic, which is all a derive `proven` says, or holds on the
        probe's draws; the companion `<name>[float]` is the same relation
        executed against
        the REAL code in float: at every corner of the declared domain and
        at sampled interior points, unbounded directions running to the
        claim's resolved pseudo-infinity (`records.operational_range`:
        claim, function level or `MATHEMA_PSEUDO_INFINITY`) when one
        applies and to the number representation's maximum
        (`_sampling.representation_reach`, sampled log-uniformly)
        otherwise. A raise, a NaN, or an inf or a precision loss where the
        relation fails on the executed values falsifies it with that point
        as the witness; otherwise it holds, over the points it executed.

    Notes:
        `None` when the claim has no point evaluation against the code
        (a calculus form, a law that won't compile): a limit or an
        integral is a claim about the mathematics only. The companion
        carries the parent's surface, so it gates exactly when the
        parent does. A sweep the wall-clock cap cuts short is
        `unknown`, naming the point that was executing. `budget`, when
        given, is the total number of points drawn, corners included
        (the caller's trials); otherwise every corner plus the
        corroboration budget of interior points. `missing` lists the
        missing values the claim's completed domain admits, `(param,
        word, value)`: each is executed at the first domain corner,
        after the corners and before the sampled points; a container's
        floor is listed the same way (its word None for an item that
        holds no hole). Parameters sharing a dimension are also executed
        together at its least size (the evaluator's `small_points`),
        after the corners and before the sampled points, and count toward
        `budget` as corners do. `holes`, `{param: [value, ...]}`, are the hole
        values a container's slots admit, carried by its sampled draws.
        A point where the code returns a missing value or raises at a
        missing input is classified, never judged. `excluded`, when given,
        is a predicate over points that the claim's premises leave out
        beyond its relations (`assuming f is defined`): such a point is
        never executed. `witness`, when given, receives the executed
        point a falsification names, under `"point"`.
    """
    from . import corroboration as C
    from ._sampling import representation_reach
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .records import operational_infinity, operational_range
    resolved = operational_infinity(cj)
    cap = operational_range(cj)
    descriptor, representation, representation_word = \
        companion_representation(cj_domain, facts)
    # the admitted missing values, a container's by slot and a scalar's
    # as the parameter's own value, which the kit admits beside the
    # domain's own points
    holes = {p: list(v) for p, v in (holes or {}).items()}
    for p, _w, v in (missing or ()):
        if not isinstance(v, (list, tuple, dict)):
            holes.setdefault(p, []).append(v)
    deps = _point_evaluator(cj, fn, facts, cj_domain, bound_funcs, assum,
                            cap=cap, reach=representation.max_magnitude,
                            sequences=True, holes=holes, exact_premises=True)
    if deps is None:
        return None
    if excluded is not None:
        inside = deps["admits"]
        deps["admits"] = lambda point: inside(point) and not excluded(point)
    name = companion_name(parent.name, descriptor)
    # the companion's calls are filed under its own name
    from .policy import _CLAIM as _policy_claim
    _policy_claim.set(name)
    top = float(representation.max_magnitude or representation_reach())
    reach = cap if cap is not None else (-top, top)
    reach_text = _reach_text(deps["names"], cj_domain, resolved, reach)
    try:
        small = _with_timeout(lambda: deps["evaluate"].small_points(deps["admits"]),
                              FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        small = []
    corners = list(deps["corners"]) + small
    missing_corners = [{**corners[0], p: v} for p, _w, v in (missing or ())
                       if corners and p in deps["names"]]
    # the admitted missing inputs run first, so each is executed and
    # recorded whatever a domain corner does
    corners = missing_corners + corners
    # the admitted missing inputs run beside the budget, which is the
    # computation line's numbers
    interior = (C._CORROBORATION_BUDGET if budget is None
                else max(0, int(budget) - (len(corners) - len(missing_corners))))
    # a claim over finite sets only is its listed points, each run once
    listed = _listed_points(deps["names"], cj_domain)
    admits = deps["admits"]
    if listed is not None:
        corners, interior = listed, 0
        listed_ids = {id(pt) for pt in listed}
        admits = (lambda pt: id(pt) in listed_ids)  # noqa: E731
    scale = 1.0 if budget is None else max(
        1.0, float(budget) / (len(corners) + C._CORROBORATION_BUDGET))
    finite = None if listed is not None else _finite_plan(
        cj, fn, facts, deps, cj_domain, corners, admits, scale)
    coverage = None
    if finite is not None:
        corners, interior = finite.points, finite.sampled
        if finite.coverage.full:
            # the admitted missing inputs still run first, for the
            # policy lines
            corners = missing_corners + corners
        coverage = finite.coverage
    elif listed is None:
        targeted, coverage = _interval_discontinuities(
            cj, fn, facts, deps, cj_domain, corners)
        corners = corners + targeted
        if coverage is not None:
            coverage.random = interior
    if coverage is not None and not coverage.full:
        # the missing inputs are the policy lines' trials, not this line's
        coverage.edge_cases = max(0, coverage.edge_cases - len(missing_corners))
    corner_count = sum(1 for c in corners if admits(c))
    small_count = sum(1 for c in small if admits(c))
    # the admitted missing inputs run for the policy lines, not as points
    # of the computation line
    holes_run = sum(1 for c in missing_corners if admits(c)) if listed is None else 0
    # what stands behind the parent: a proof, or the probe's draws
    proven = str(parent.verdict or "").split(":", 1)[0] == "proven"
    standing = (f"{parent.name} is mathematically proven" if proven else
                f"{parent.name} holds on the probe's draws, where derive "
                f"did not decide it")
    said = f"{parent.name} is proven" if proven else standing
    progress = C.StabilitySweep()
    try:
        sweep = _with_timeout(
            lambda: C.sweep_stability(deps["probe_finite"], deps["names"],
                                      sample=deps["sample"],
                                      corners=corners,
                                      admits=admits,
                                      budget=interior, progress=progress),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        at = (_fmt_point(progress.in_flight, deps["names"])
              if progress.in_flight else "")
        return Probe(
            name, parent.statement, "unknown", route="probe",
            n=progress.checked,
            note=f"the computation of {parent.name} in "
                 f"{representation_word}; "
                 f"the sweep hit the {FAST_TIMEOUT_SECONDS}s wall-clock cap"
                 + (f" executing {at}" if at else "")
                 + (f"; {reach_text}" if reach_text else ""),
            meta={"mathema.timeout": "fast"})
    tried: dict = {}
    for p, w, v in (missing or ()):
        if w and missing_corners and p in deps["names"]:
            # a scalar's value as executed, a container's member word
            said = w if isinstance(v, (list, tuple, dict)) else repr(v)
            if said not in tried.get(p, []):
                tried.setdefault(p, []).append(said)
    tried_meta = {"mathema.missing": {"tried": tried}} if tried else {}
    from .probing import executed_missing, with_executed
    tried_meta = with_executed(tried_meta, executed_missing(deps)) or {}
    drawn = getattr(deps["evaluate"], "drawn", None)
    if drawn is not None and drawn.meta():
        tried_meta = {**tried_meta, "mathema.drawn": drawn.meta()}
    numbers = max(0, sweep.checked - holes_run)
    if listed is not None:
        what = (f"the {representation_word} computation of {parent.name} ran at "
                + _listed_words(listed, deps["names"])
                + (f"; {reach_text}" if reach_text else ""))
    elif coverage is not None:
        what = (f"the {representation_word} computation of {parent.name} ran "
                + coverage.words(numbers)
                + (f"; {reach_text}" if reach_text else ""))
    else:
        inner = max(0, sweep.checked - corner_count)
        listing = ["every corner",
                   *([f"{small_count} small point{'s' if small_count != 1 else ''}"]
                     if small_count else []),
                   f"{inner} interior point{'s' if inner != 1 else ''}"]
        what = (f"the {representation_word} computation of {parent.name} ran at "
                f"{numbers} points: " + _and_words(", ".join(listing))
                + (f"; {reach_text}" if reach_text else ""))
    # the points a discontinuity analysis chose are the route's mechanism
    float_route = ("probe:semi_analytical"
                   if coverage is not None and coverage.at_discontinuities
                   else "probe")
    if sweep.fragile_point is not None:
        if witness is not None:
            witness["point"] = dict(sweep.fragile_point)
        pt = _fmt_point(sweep.fragile_point, deps["names"])
        remedy = ("narrow the domain, "
                  + ("" if not reach_text else
                     "lower the |inf| binding, " if cap is not None else
                     "declare an |inf| for the unbounded directions, ")
                  + "fix the code, or state the claim with "
                    "route derive:math_only")
        # a covered call's computation region, when the compendium
        # states one and the failing point lies outside it
        from .compendium import computation_diagnosis
        covered = computation_diagnosis(fn, facts, sweep.fragile_point)
        from .conjecture import _inside_as_written
        # a point outside the domain as written (a double past a written
        # end) is the computation's, never the mathematics'
        exact = _exact_claim_at(cj, fn, facts, sweep.fragile_point, assum)
        if exact is False and not _inside_as_written(cj, sweep.fragile_point):
            exact = None
        if exact is False:
            # the claim is false at the executed point in exact
            # arithmetic too: the proof, not the computation, failed
            return Probe(
                name, parent.statement, "falsified", route=float_route,
                n=numbers, counterexample=f"{pt}: {sweep.detail}",
                note=what,
                sketch=(f"the proof of {parent.name} failed: at {pt} the "
                        f"claim is false in exact arithmetic as well as in "
                        f"the computation ({sweep.detail})" if proven else
                        f"{standing}, but at {pt} the claim is false in "
                        f"exact arithmetic as well as in the computation "
                        f"({sweep.detail})"),
                meta={"mathema.proof_contradicted": pt})
        if sweep.detail.startswith("f returned None from present inputs"):
            # a None the return type does not declare: no value, whatever
            # the mathematics says; the witness carries the call and why
            return Probe(
                name, parent.statement, "falsified", route=float_route,
                n=numbers, counterexample=f"{pt}: {sweep.detail}", note=what,
                sketch=f"{said}, but its computation gives no value "
                       f"at {pt}: {sweep.detail}",
                stratum={**({"mathematics": "sound"} if proven else {}),
                         "blame": "implementation",
                         "cause": "implementation:absent", "witness": pt},
                meta=tried_meta or None)
        relation_failed = sweep.detail.startswith("the relation fails")
        found = None
        if relation_failed:
            # what the conditioning at the witness says about the miss
            from . import _conditioning
            last = deps["evaluate"].last_miss()
            gap, reference = last if last is not None else (0.0, 0.0)
            called = deps["evaluate"].last_args() or dict(sweep.fragile_point)
            exact_at = getattr(deps["evaluate"], "exact_at", None)
            found = _conditioning.at_miss(
                fn, facts, called, gap, reference, cj_domain,
                calls=_returned_calls(deps["evaluate"].calls(), facts),
                reduces=_conditioning.claim_reduces(cj),
                exact_at=(lambda point: _capped_exact(exact_at, point))
                if exact_at is not None else None)
        conditioned = f"; {found['words']}" if found else ""
        found_meta = {"mathema.conditioning": found} if found else {}
        if exact is None and relation_failed:
            # finite values that contradict the proof: whether the
            # mathematics holds at that point was not decided here
            return Probe(
                name, parent.statement, "falsified", route=float_route,
                n=numbers, counterexample=pt, note=what,
                sketch=f"{said}, but its computation "
                       f"fails at {pt}: {sweep.detail}{conditioned}; "
                       + (f"{covered}; " if covered else "")
                       + f"{remedy}",
                meta={**(tried_meta or {}), **found_meta} or None)
        return Probe(
            name, parent.statement, "falsified", route=float_route,
            n=numbers, counterexample=pt, note=what,
            sketch=f"{standing}, but its "
                   f"computation fails at {pt}: {sweep.detail}"
                   + (": precision loss" if relation_failed else "")
                   + ("; the claim holds there in exact arithmetic"
                      if exact else "")
                   + f"{conditioned}; "
                   + (f"{covered}; " if covered else "")
                   + f"{remedy}",
            # a proof that coexists with the executed break is the
            # evidence that the mathematics is sound and the code is not;
            # the probe's draws are no such evidence
            stratum={**({"mathematics": "sound"} if proven else {}),
                     "blame": "implementation",
                     "cause": "implementation:numerical-instability",
                     "representation": representation.tag, "witness": pt},
            meta={**(tried_meta or {}), **found_meta} or None)
    if sweep.undecided:
        at = _fmt_point(sweep.undecided_point, deps["names"])
        return Probe(name, parent.statement, "unknown", route=float_route,
                     n=numbers,
                     note=f"{what}; the claim's own side could not be "
                          f"evaluated at {sweep.undecided} point"
                          f"{'s' if sweep.undecided != 1 else ''}, first at "
                          f"{at}: {sweep.undecided_detail}",
                     meta=tried_meta or None)
    if numbers == 0:
        return Probe(name, parent.statement, "skipped", route=float_route,
                     note=f"{what}; no in-domain point satisfied the "
                          f"claim's premises, so nothing was executed")
    largest = deps["evaluate"].largest_pass()
    if largest is not None:
        from .conjecture import passed_within_words
        gap, allowance, at = largest
        what = f"{what}; " + passed_within_words(
            cj.relation, gap, _fmt_point(at, deps["names"]) if at else None,
            allowance, cj.tolerance)
    return Probe(name, parent.statement, "holds", route=float_route,
                 n=numbers, note=what, meta=tried_meta or None)
