# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The built-in claim families: per-claim-name adjudication techniques
registered with `mathema.families` and found by `check_conjectures()`
at adjudication time.

Two kinds live here:

- `probe:algorithmic` families, pairwise/finite-difference sampling
  techniques for claims derive can't decide (monotonicity, affine-ness,
  convexity/concavity), the route a `route="best"` claim falls back to.
- derive-route families, symbolic/structural checks with no sampling
  at all (`is_numerically_stable`'s pole-containment disproof,
  `is_number_set_safe[param]`'s restricted-real-domain check,
  `is_pole_safe[param]`'s pole-containment check), each returning a
  `symbolic.ProofResult` or `None` to decline. The safety predicates
  also carry targeted empirical halves (`_pole_probe`/
  `_builtin_probe`/`_missing_probe`), trials at hazard-informed
  points rather than blind samples.

Registration is explicit: the package `__init__` calls
`_register_builtin_claim_families()` once at import time, rather than
this module registering itself as an import side effect.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .analysis import Facts

import functools
import math
import numbers
import inspect
import random
import sys
from decimal import Decimal
from fractions import Fraction

from ._sampling import _finite_bounds as _finite_bounds, _synth_scalar as _synth_scalar
from .f import _is_nonfinite as _is_nonfinite
from ._float_rational import exact_rational as _exact_rational
from .grammar import Domain
# hazard knowledge (which parameters face which hazard kinds, and the
# restricted builtins' own accepted ranges) lives in mathema.hazards,
# the shared registry; re-exported names keep this module's public
# shape for existing importers.
from .hazards import (_SAFE_RANGE as _SAFE_RANGE,
                      _missing_guard_params as _missing_guard_params,
                      _pole_bearing_params as _pole_bearing_params,
                      _restricted_domain_targets as _restricted_domain_targets)
from .probing import (_fmt, _fmt_coordinate, _pinned_float_env, _points_for_probe, _pole_safety,
                      _poles_by_var, _synth, call_arguments)
from .runtime_types import SEQUENCE_KINDS
from .runtime_types import annotated_container as _annotated_container
from .runtime_types import as_annotated as _as_annotated
from . import _exits
from . import families as _families
from ._exits import exception_name
from ._signatures import callable_signature

# --- probe:algorithmic families: monotonicity, affine-ness, convexity ------
#
# The claim-family registry's (mathema.families) probe-tier route for
# a claim derive can't decide, clamp01's own monotonic_increasing[x]/
# monotonic_decreasing[x] (a Heaviside-gated Min/Max sympy can't settle
# the sign of) is the concrete case this was built against. Registered
# under the claim's own base name (the part before "[param]"), found by
# check_conjectures() the same way DotFamily is found by name today,
# just keyed by claim name instead of function shape. Reuses the exact
# pairwise/finite-difference techniques the original hardcoded
# `monotone` probe used before the battery migration retired it for
# having no derive-route equivalent, a revival, not new math.


def _claim_target_param(name: str) -> str | None:
    """The parameter a claim like "monotonic_increasing[x]" names,
    or None if the claim's own name carries no bracketed parameter."""
    if name.endswith("]") and "[" in name:
        return name[name.index("[") + 1:-1]
    return None


def _held_at_none(fn, facts: Facts, domain: "dict | None") -> frozenset:
    """Intent:
        The parameters a probe holds at their `None` default instead of
        drawing them: each with no annotation and a default of `None`
        that the claim's domain does not bind. Such a parameter is
        absent unless the claim says otherwise, and its type is not
        known to draw from; an annotated one (`scale: Optional[float] =
        None`) is drawn inside its type.
    """
    try:
        sig = callable_signature(fn).parameters
    except (TypeError, ValueError):
        return frozenset()
    held = set()
    for p in facts.params:
        spec = sig.get(p)
        bound = (domain or {}).get(p)
        if spec is None or spec.default is not None \
                or spec.annotation is not spec.empty:
            continue
        if bound is not None and not getattr(bound, "bare", False):
            continue
        held.add(p)
    return frozenset(held)


def _typed_element_draw(fn, p: str, domain: "dict | None", rng):
    """Intent:
        A drawer of one element for the sequence parameter `p` when its
        annotation states an int, bool or str element type: each draw
        inside the parameter's binding in `domain`, held to that type
        (`probing.typed_element_bound`); None when the annotation states
        no such type.
    """
    from .probing import typed_element_bound
    from .runtime_types import annotated_element
    if annotated_element(fn, p) not in ("int", "bool", "str"):
        return None
    bound = typed_element_bound(fn, p, (domain or {}).get(p))
    return lambda: _synth("float", rng, bound)


def _synth_other_params(fn: Callable[..., Any], facts: Facts, target: str, domain: dict,
                        rng: random.Random) -> list:
    """One synthesized positional-argument list for every parameter of
    fn except target, in facts.params order; target itself is left
    as None, filled in by the caller once per sample point. Each is
    drawn by its kind, and a parameter `_held_at_none` holds is None."""
    held = _held_at_none(fn, facts, domain)
    args: list = []
    for p in facts.params:
        if p == target or p in held:
            args.append(None)
            continue
        k = facts.param_kinds.get(p, "unknown")
        if k in SEQUENCE_KINDS:
            from .probing import typed_element_bound
            args.append(_synth(k, rng, typed_element_bound(fn, p, None)))
            continue
        args.append(_synth(k, rng, domain.get(p)))
    return args


#: the raises of the calls the running trial round made through
#: `_call_with_target`, `[(target, arguments, raised)]`; None outside a
#: round
_ROUND_RAISES: "ContextVar[list | None]" = ContextVar("mathema_round_raises",
                                                     default=None)


def _call_with_target(fn: Callable[..., Any], facts: Facts, target: str, args: list,
                      value: Any) -> Any:
    """Intent:
        Call fn with `args` (one per parameter, in `facts.params` order)
        and `target` at `value`. A raise inside a trial round is logged
        for the round (`_ROUND_RAISES`) and raised on.
    """
    values = dict(zip(facts.params, args))
    values[target] = value
    call_args, call_kwargs = call_arguments(fn, facts.params, values)
    try:
        return _exits.call(fn, *call_args, **call_kwargs)
    except Exception as exc:
        log = _ROUND_RAISES.get()
        if log is not None:
            log.append((target, dict(values), exception_name(exc)))
        raise


def _placed(values: dict, rng: random.Random, keep=(),
            solve: bool = True) -> "dict | None":
    """Intent:
        `values` (parameter to drawn value) on the surface of the
        running claim's equality premises (`_premises.current()`),
        leaving the parameters in `keep` as drawn: a premise-drawn
        parameter is redrawn on its surface and, when `solve`, the
        solved equality's variable is computed from the others. None
        when the solved value falls outside its declared bound (the
        point is not a trial); `values` unchanged when the claim has
        no premise.
    """
    from . import _premises
    guard = _premises.current()
    if guard is None:
        return values
    only = frozenset(values) - frozenset(keep)
    return guard.place(values, rng, only=only, solve=solve)


def _admitted(values: dict) -> bool:
    """Whether `values` is inside the running claim's premises; True
    when the claim has none."""
    from . import _premises
    guard = _premises.current()
    return guard is None or guard.admits_point(values)


def _probe_trials(fn: Callable[..., Any], facts: Facts, target: str, domain: dict,
                  rng: random.Random, trials: int,
                  trial: Callable[[list], Any]) -> tuple[str, int, Any]:
    """Intent:
        The one trial loop every probe:algorithmic technique runs:
        synthesize the non-target arguments (a parameter an equality
        premise fixes is drawn on its surface), hand them to `trial`,
        count only the evaluable rounds, stop at the first
        counterexample. A round whose call lies outside the claim's
        premises (`_premises.PremiseRejected`) is not a trial. A
        counterexample reporting a raise is the target's only when the
        raise goes away with the target at an ordinary value
        (`_hazard_blame`); a round where no draw of the other arguments
        tells them apart is not counted, and the run is then "unknown"
        unless a later round falsifies.

    Notes:
        `trial(args)` returns None (nothing evaluable this round,
        not counted), True (the property held at this round's
        samples), or a counterexample string (falsifies outright).
        The returned triple is the (verdict, n_checked,
        counterexample) shape the probe:algorithmic route reports;
        no evaluable round at all is "skipped", and a full clean run
        is "holds", never "proven", because a sampling loop can
        witness violation but not absence.
    """
    from ._premises import PremiseRejected
    checked = 0
    undecided = None
    for _ in range(trials):
        args = _synth_other_params(fn, facts, target, domain, rng)
        placed = _placed(dict(zip(facts.params, args)), rng, keep=(target,),
                         solve=False)
        if placed is None:
            continue
        args = [placed[p] for p in facts.params]
        token = _ROUND_RAISES.set([])
        try:
            outcome = trial(args)
        except PremiseRejected:
            # a call outside the claim's premises is not a trial
            continue
        finally:
            raises = _ROUND_RAISES.get() or []
            _ROUND_RAISES.reset(token)
        if outcome is None:
            continue
        if outcome is not True:
            verdict, said = _hazard_blame(fn, facts, domain, outcome, raises)
            if verdict == "unknown":
                undecided = undecided or said
                continue
            checked += 1
            if verdict == "falsified":
                return "falsified", checked, said
            continue
        checked += 1
    if undecided is not None:
        return "unknown", checked, undecided
    if checked == 0:
        return "skipped", 0, None
    return "holds", checked, None


def _hazard_blame(fn: Callable[..., Any], facts: Facts, domain: dict, cx: str,
                  raises: list) -> tuple[str, str]:
    """Intent:
        Whose the raise a trial's counterexample `cx` reports is: the
        target's, at the input the round gave it, or another argument's.
        The raise is the last one the round logged whose exception the
        counterexample names. The same call is made with the target at
        an ordinary value and every other argument held, then at other
        draws of the other arguments (`_missing_policy.separate`).
        `("falsified", text)` when the raise is the target's, the text
        the raising call and the ordinary call returning on its first
        line (`f(a=1, name='é') raises E; with name='a' it returns
        b'a'`), `cx` on the next; `("holds", "")` when a draw
        of the other arguments lets f run at the target's input;
        `("unknown", why)` when no draw tells the two apart. A
        counterexample that names no logged raise, or a function of one
        parameter, stays as it is.
    """
    import re
    named = [r for r in raises if re.search(rf"\b{re.escape(r[2])}\b", cx)]
    if not named or len(facts.params) < 2:
        return "falsified", cx
    target, point, raised = named[-1]
    ordinary = _ordinary_values(facts, target, point[target], domain.get(target))
    if not ordinary:
        return "falsified", cx
    from ._missing_policy import Presence, separate

    def call_at(at: dict) -> tuple:
        from ._premises import PremiseRejected
        call_args, call_kwargs = call_arguments(fn, facts.params, at)
        try:
            with _pinned_float_env():
                return _exits.call(fn, *call_args, **call_kwargs), None
        except PremiseRejected:
            return None, "PremiseRejected"
        except Exception as exc:
            return None, exception_name(exc)

    def cleared(at: dict, params, attempt: int) -> dict:
        return {**at, target: ordinary[attempt % len(ordinary)]}

    held = _held_at_none(fn, facts, domain)
    presence = Presence({p: facts.param_kinds.get(p, "unknown") for p in facts.params
                         if p != target and p not in held}, dict(domain))
    found = separate(call_at, point, (target,), cleared, presence)
    if found.moved is not None:
        _, again = call_at(found.moved)
        if again is None:
            return "holds", ""
        if again != raised:
            found = type(found)((), others=found.others)
    if found.present is not None and (found.owners or found.moved is not None):
        at, output, _ = found.present
        both = (f"{_call_text(facts, {**at, target: point[target]})} raises {raised}; "
                f"with {target}={_short_value(at[target])} it returns "
                f"{_short_value(output, argument=False)}")
        return "falsified", f"{both}\n{cx}"
    from .policy import _and
    others = list(found.others)
    return "unknown", (
        f"f raised {raised} at {target} = {_short_value(point[target])} and again "
        f"at {target} = {_short_value(ordinary[0])}, on every draw of {_and(others)} "
        f"tried, so the raise is not {target}'s and nothing says what f does at "
        f"that {target}")


def _call_text(facts: Facts, at: dict) -> str:
    """The call at `at` in Python spelling, by name: `f(language=0.5,
    name='a')`, a large container by its shape and a first row."""
    from ._shapes import witness_text
    return "f(" + ", ".join(f"{p}={witness_text(at[p]) or _short_value(at[p])}"
                            for p in facts.params) + ")"


def _ordinary_values(facts: Facts, target: str, hazard: Any, bound) -> list:
    """Intent:
        Values of `target` that are no hazard, inside its `bound`, for
        the call a hazard input's raise is read against: for text, short
        plain words, then draws of the bound's languages that are none of
        their hazards; otherwise draws of the parameter's kind. Never the
        `hazard` itself; empty when nothing qualifies.
    """
    from ._missing_policy import _NO_VALUE, Presence, _same_output
    from .domain import domain_contains
    candidates: list = []
    if isinstance(hazard, str):
        candidates = ["a", "abc", "hello", "x1"]
        if getattr(bound, "base_type", None) == "L":
            rng = random.Random(7)
            for _, language in _language_pieces(bound):
                spare = {h.value for h in language.hazards() if isinstance(h.value, str)}
                for _ in range(8):
                    try:
                        v = language.sample(rng)
                    except Exception:
                        break
                    if v not in spare:
                        candidates.append(v)
    else:
        presence = Presence({target: facts.param_kinds.get(target, "unknown")},
                            {target: bound} if bound is not None else {})
        for attempt in range(8):
            v = presence.value(target, attempt)
            if v is not _NO_VALUE:
                candidates.append(v)

    def admitted(v) -> bool:
        if _same_output(v, hazard):
            return False
        if bound is None:
            return True
        try:
            return bool(domain_contains(v, bound))
        except Exception:
            return False
    return [v for v in candidates if admitted(v)]


def _short_value(v: Any, argument: bool = True) -> str:
    """A value as a witness shows it (an `argument` at full precision, so
    the call reads back as the one made), a long one cut to its start."""
    shown = _witness_coordinate(v) if argument else _witness_value(v)
    if len(shown) <= 60:
        return shown
    size = f" ({len(v)} characters)" if isinstance(v, str) else ""
    return f"{shown[:40]}...{size}"


def _written_inside(piece) -> tuple:
    """An interval piece's ends, each written end (not a reach the
    piece marks) moved to the nearest float inside the interval as
    written (`_sampling._inside_as_written`)."""
    from ._sampling import _inside_as_written
    lo, hi = piece[0], piece[1]
    moved_lo, moved_hi = _inside_as_written(
        lo, hi, getattr(piece, "exact_lo", None),
        getattr(piece, "exact_hi", None))
    return (lo if getattr(piece, "reach_lo", False) else moved_lo,
            hi if getattr(piece, "reach_hi", False) else moved_hi)


def _interval_ends(bounds) -> "tuple[float, float] | None":
    """Intent:
        The finite interval hull of a sampling bound: a plain `(lo, hi)`
        pair, or a `Domain` made of interval pieces (what a type marker
        such as `Probability` produces). None when the bound has no
        interval hull (no bound at all, a discrete set, a complex
        rectangle).
    """
    if isinstance(bounds, tuple) and not isinstance(bounds, frozenset):
        return _finite_bounds(*_written_inside(bounds))
    if isinstance(bounds, Domain) and bounds.pieces:
        spans = [p for p in bounds.pieces
                 if isinstance(p, tuple) and not isinstance(p, frozenset)
                 and not any(isinstance(v, complex) for v in p)]
        if len(spans) != len(bounds.pieces):
            return None
        ends = [_finite_bounds(*_written_inside(p)) for p in spans]
        return min(lo for lo, _ in ends), max(hi for _, hi in ends)
    return None


def _held_text(facts, target: str, args: list) -> str:
    """Intent:
        The parameters a pairwise trial held fixed while it moved
        `target`, as `name = value` pairs (a large container by its
        shape and a first row); empty for a one-parameter function.
    """
    from ._shapes import witness_text
    return ", ".join(f"{p} = {witness_text(v) or _witness_coordinate(v)}"
                     for p, v in zip(facts.params, args) if p != target)


#: a shape probe's call the function's own guard refused, or one made at
#: a missing argument: outside the working domain, no trial
_REFUSED = object()

#: a shape probe's call whose float64 run overflowed: the mathematics
#: there is not shown by the computation, no trial
_OVERFLOWED = object()


def _shape_call(fn, facts, target: str, args: list, x) -> tuple:
    """Intent:
        One call a shape probe makes, with `target` at `x`, as
        `(value, no_value)`. `no_value` is None when the call returned a
        value, and otherwise says how the call had none: a raise that is
        not the function's own guard, a nan, or a None its return type
        does not admit. `value` is `_REFUSED` when the function's own
        guard rejected the call or the call raised at a missing
        argument, and `_OVERFLOWED` when the float64 run overflowed (an
        OverflowError, or an infinity returned that the body does not
        write, `_infinity_is_written`): an overflow is the
        computation's, never a shape claim's counterexample. An
        infinity the body writes is no value.

    Raises:
        PremiseRejected: the call lies outside the claim's premises.

    Notes:
        A None under a return type that admits it is returned as the
        value with no `no_value`: the missing-value policy reads it.
    """
    from ._missing_words import declared_optional_return, value_shown
    from ._premises import PremiseRejected
    from .conjecture import deliberate_raise
    from .domain import is_missing
    try:
        with _pinned_float_env():
            value = _call_with_target(fn, facts, target, args, x)
    except PremiseRejected:
        raise
    except Exception as exc:
        if deliberate_raise(exc, fn) or any(
                is_missing(a) for p, a in zip(facts.params, args)
                if p != target):
            return _REFUSED, None
        if not _no_overflow(None, exc):
            return _OVERFLOWED, None
        return None, f"raised {exception_name(exc)}"
    if value is None:
        return value, (None if declared_optional_return(fn) else
                       "returned None, which its return type does not "
                       "admit")
    scalar = not _is_array_like(value) or getattr(value, "shape", None) == ()
    if scalar and _is_nonfinite(value):
        if not _no_overflow(value, None) \
                and not _infinity_is_written(fn, facts, target, args, x):
            return _OVERFLOWED, None
        return value, f"returned {value_shown(value)}"
    return value, None


def _infinity_is_written(fn, facts, target: str, args: list, x) -> bool:
    """Intent:
        Whether an infinity the call returned is the body's own (a
        literal such as `math.inf` on the path taken), not an overflow:
        the body read exactly (`_exact_body.exact_callee`) on the call's
        exact arguments returns an infinity too. An overflow reads as a
        finite value there; a body the reading cannot follow, or does
        not finish within the fast wall-clock cap, is not shown to write
        one.
    """
    import math as _math

    from ._exact_body import exact_callee
    from ._exact_side import to_exact
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    try:
        out = _with_timeout(
            lambda: _call_with_target(exact_callee(fn), facts, target,
                                      [to_exact(a) for a in args],
                                      to_exact(x)),
            FAST_TIMEOUT_SECONDS)
    except Exception:
        return False
    if isinstance(out, float):
        return _math.isinf(out)
    sympy = sys.modules.get("sympy")
    return sympy is not None and isinstance(out, sympy.Basic) \
        and out in (sympy.oo, -sympy.oo)


def _with_overflow_reason(result, target: str, overflowed: dict):
    """Intent:
        A shape probe's result once some call overflowed: a run that
        found no counterexample is unknown, with the reason that the
        float64 run overflowed at the first such point, since the
        mathematics there is not what the computation shows. A
        counterexample found elsewhere stands.
    """
    if not overflowed or result is None or result[0] not in ("holds",
                                                             "skipped"):
        return result
    return ("unknown", result[1],
            f"the float64 run overflowed at {target} = "
            f"{_fmt_coordinate(overflowed['at'])}, where the mathematics "
            f"has a value the computation does not show, and an overflow "
            f"is judged by is_computation_safe")


def _no_value_witness(target: str, x, no_value: str, held: str) -> str:
    """The counterexample a shape probe reports at a point of the
    domain where f has no value."""
    return (f"{target} = {_fmt_coordinate(x)}"
            f"{f' at {held}' if held else ''}: f {no_value}, no value; "
            f"narrow the claim's domain to where every call returns a "
            f"value")


def _monotone_probe(fn, facts, cj, domain: dict, rng: random.Random,
                    trials: int, *, increasing: bool):
    """Pairwise-sampling monotonicity: per trial, two ordered values of
    the claim's own target parameter, every other parameter freshly
    sampled, checking f(x1) <= f(x2) (increasing) or f(x1) >= f(x2)
    (decreasing). Necessary, not sufficient, like every probe
    technique, a real counterexample still falsifies for real, but
    "holds" here means "no violation found in `trials` pairs", not
    proof. Returns (verdict, n_checked, counterexample) or None to
    decline (the claim doesn't name a real scalar parameter of fn)."""
    target = _claim_target_param(cj.name)
    if target is None or target not in facts.params:
        return None
    if facts.param_kinds.get(target) != "scalar":
        return None
    bounds = domain.get(target)
    no_value: dict = {}
    overflowed: dict = {}

    def trial(args):
        x1 = _synth("float", rng, bounds)
        x2 = _synth("float", rng, bounds)
        if x1 == x2:
            return None
        if x1 > x2:
            x1, x2 = x2, x1
        (v1, gone1), (v2, gone2) = (_shape_call(fn, facts, target, args, x)
                                    for x in (x1, x2))
        for x, gone in ((x1, gone1), (x2, gone2)):
            if gone is not None:
                return _no_value_witness(target, x, gone,
                                         _held_text(facts, target, args))
        for x, v in ((x1, v1), (x2, v2)):
            if v is _OVERFLOWED:
                overflowed.setdefault("at", x)
        if any(v is _REFUSED or v is _OVERFLOWED for v in (v1, v2)):
            return None
        for x, v in ((x1, v1), (x2, v2)):
            if not _a_value(v):
                # a None the return type admits, or a value that is no
                # number, has no order: skipped, and said
                no_value.setdefault("at", (x, v))
                return None
        e1, e2 = _exact_real(v1), _exact_real(v2)
        if e1 is None or e2 is None:
            # a value that is no real number has no direction
            return None
        slack = Fraction(1, 10 ** 9)
        ok = (e1 <= e2 + slack) if increasing else (e1 >= e2 - slack)
        if ok:
            return True
        direction = "increasing" if increasing else "decreasing"
        held = _held_text(facts, target, args)
        return (f"{target} = {_fmt_coordinate(x1)} -> {v1!r}, "
                f"{target} = {_fmt_coordinate(x2)} -> {v2!r}"
                f"{f' at {held}' if held else ''} (not {direction})")

    result = _probe_trials(fn, facts, target, domain, rng, trials, trial)
    result = _with_overflow_reason(result, target, overflowed)
    return _with_no_value_note(result, fn, target, cj, no_value)


def _a_value(v) -> bool:
    """Whether `v` is a real number a probe can compare: not None, not a
    NaN, not something that is no number at all. An integer beyond float
    range is a value."""
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, numbers.Integral):
        return True
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    except OverflowError:
        return True
    return f == f


def _is_array_like(v) -> bool:
    """Whether `v` is an array, a Series or another value whose `==`
    answers element by element."""
    return hasattr(v, "shape") and hasattr(v, "__array__")


def _exact_real(v) -> "Fraction | None":
    """A real result as the exact rational it is (an integer of any
    size, a float, a Decimal, a Fraction), None for an infinity, a nan
    or a value that is no real number."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, numbers.Integral):
        return Fraction(int(v))
    if isinstance(v, (Fraction, Decimal)):
        try:
            return Fraction(v)
        except (ValueError, OverflowError):
            return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return Fraction(f) if math.isfinite(f) else None


def _with_no_value_note(result, fn, target: str, cj, no_value: dict):
    """A family probe's result with a sentence saying it skipped the
    points where the function gave no value, when it did."""
    if not no_value or result is None:
        return result
    from ._missing_words import declared_optional_return, value_shown
    x, v = no_value["at"]
    declared = declared_optional_return(fn)
    what = "returns None" if v is None else f"returns {value_shown(v)}"
    family = (cj.name or "").split("[", 1)[0]
    said = (f"f {what} at {target} = {value_shown(x)}"
            + (f" ({declared})" if declared and v is None else "")
            + f"; the {family} check skipped the points with no value")
    return (*result, {"mathema.sampled": said})


def _second_difference_probe(fn, facts, cj, domain: dict, rng: random.Random,
                             trials: int, *, kind: str):
    """Finite-difference second-derivative sign: per trial, a base
    point x0 and a small step h (scaled to |x0|, and to the declared
    domain's width when that is narrower), checking the curvature the
    discrete second difference f(x0-h) - 2*f(x0) + f(x0+h) gives
    against zero within a tolerance relative to f's own size there; "affine" wants ~=0, "convex" wants >= -tolerance, "concave"
    wants <= tolerance. A real approximation, not exact: finite-
    difference noise means a genuinely borderline function can go
    either way near the tolerance band, the same honesty every other
    probe technique in this module already carries."""
    target = _claim_target_param(cj.name)
    if target is None or target not in facts.params:
        return None
    if facts.param_kinds.get(target) != "scalar":
        return None
    bounds = domain.get(target)
    lo, hi = _interval_ends(bounds) or (None, None)
    no_value: dict = {}
    overflowed: dict = {}

    def trial(args):
        x0 = _synth("float", rng, bounds)
        if not math.isfinite(x0):
            return None
        # a step on the scale of the point itself (and of the domain when
        # it is narrower), kept inside the domain
        h = abs(x0) * 1e-3 or 1e-6
        if lo is not None and hi is not None:
            h = min(h, (hi / 2 - lo / 2) * 2e-3) if hi > lo else h
            room = min(x0 - lo, hi - x0)
            if room <= 0:
                return None
            h = min(h, room)
        h = max(h, abs(x0) * 1e-12, 1e-300)
        if lo is not None and hi is not None and (x0 - h < lo or x0 + h > hi):
            return None
        calls = [(x, *_shape_call(fn, facts, target, args, x))
                 for x in (x0 - h, x0, x0 + h)]
        for x, _v, gone in calls:
            if gone is not None:
                return _no_value_witness(target, x, gone,
                                         _held_text(facts, target, args))
        for x, v, _gone in calls:
            if v is _OVERFLOWED:
                overflowed.setdefault("at", x)
        if any(v is _REFUSED or v is _OVERFLOWED for _x, v, _gone in calls):
            return None
        (_, v_lo, _), (_, v_mid, _), (_, v_hi, _) = calls
        for x, v, _gone in calls:
            if not _a_value(v):
                # a None the return type admits, or a value that is no
                # number, has no curvature: skipped, and said
                no_value.setdefault("at", (x, v))
                return None
        try:
            values = (float(v_lo), float(v_mid), float(v_hi))
        except OverflowError:
            # a value too large for a float (a huge int): the curvature
            # is taken exactly, under the same tolerance
            return _exact_curvature(kind, target, x0, h, (v_lo, v_mid, v_hi))
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in values):
            # a value that is no real number has no curvature
            return None
        second_diff = values[0] - 2 * values[1] + values[2]
        # curvature, not the raw second difference: dividing by h*h
        # recovers an actual f''(x0) estimate, scale-independent of h
        # itself (a pure quadratic's curvature comes back exact
        # regardless of h or x0, confirmed directly). Comparing the
        # *raw* second difference (which shrinks as h**2) against a
        # tolerance scaled only to the function's own value magnitude
        # is the wrong reference scale entirely; it was off by orders
        # of magnitude for a real quadratic before this fix, silently
        # calling every shape "affine". A finite difference is still an
        # approximation, not exact: a curvature at the tolerance
        # boundary can be misjudged, the same honest limit every probe
        # technique in this module already carries.
        # divided by h twice, so a step near the float limit never
        # overflows h * h
        curvature = (second_diff / h) / h
        # the tolerance is relative: the bend f's own size gives at this
        # point (|f| over the squared distance from the origin, or the
        # step for a point at it), and never below the rounding noise
        # of the three values the difference is taken over
        size = max(abs(v) for v in values)
        reach = max(abs(x0), h)
        natural = (size / reach) / reach
        noise = 16 * (((8 * 2.220446049250313e-16 * size) / h) / h)
        tol = max(1e-4 * natural, noise)
        ok = (abs(curvature) <= tol if kind == "affine" else
             curvature >= -tol if kind == "convex" else
             curvature <= tol)
        if ok:
            return True
        return (f"{target} = {_fmt_coordinate(x0)}, h = {h:.3g}: curvature estimate "
                f"{curvature:.6g} does not settle {kind}")

    result = _probe_trials(fn, facts, target, domain, rng, trials, trial)
    result = _with_overflow_reason(result, target, overflowed)
    return _with_no_value_note(result, fn, target, cj, no_value)


def _exact_curvature(kind: str, target: str, x0: float, h: float,
                     values: tuple):
    """Intent:
        `_second_difference_probe`'s verdict at one point from three
        values one of which no float holds, read exactly: True when the
        curvature settles `kind` (affine, convex, concave) within the
        relative tolerance the float reading uses, the witness text when
        it does not, None when a value is no real number.
    """
    from fractions import Fraction
    try:
        lo, mid, hi = (Fraction(v) for v in values)
    except (TypeError, ValueError):
        return None
    step, at = Fraction(h), Fraction(x0)
    curvature = (lo - 2 * mid + hi) / step / step
    size = max(abs(lo), abs(mid), abs(hi))
    reach = max(abs(at), step)
    natural = size / reach / reach
    noise = 16 * (8 * Fraction(2.220446049250313e-16) * size / step / step)
    tol = max(natural / 10000, noise)
    ok = (abs(curvature) <= tol if kind == "affine" else
          curvature >= -tol if kind == "convex" else
          curvature <= tol)
    if ok:
        return True
    try:
        shown = f"{float(curvature):.6g}"
    except OverflowError:
        shown = f"{'-' if curvature < 0 else ''}beyond float64"
    return (f"{target} = {_fmt_coordinate(x0)}, h = {h:.3g}: curvature estimate "
            f"{shown} does not settle {kind}")


def _raise_or_nonfinite(out) -> "str | None":
    """What went wrong with a call's return value at a hazard point
    (`returned inf`, `returned nan`), or None when the value is finite
    or not a number at all (a non-numeric return is out of scope for a
    numeric-hazard check)."""
    try:
        as_float = float(out)
    except (TypeError, ValueError):
        return None
    if as_float != as_float or math.isinf(as_float):
        return f"returned {out!r}"
    return None


def _executed_family_witness(fn, facts, target: str, value, domain: dict,
                             failure=None, draws: int = 8):
    """Intent:
        Run the real function with `target` fixed at `value` (every
        other parameter drawn inside the declared domain) and report
        the first failure: `raised <Exception>` for a raise, else
        whatever `failure(returned_value)` names. Returns
        (what_happened or None, number_of_calls_made).

    Notes:
        With a single parameter one call is the whole question; with
        more, up to `draws` draws of the other parameters are tried,
        from a fixed seed so the witness is reproducible. A failing
        call is a witness for the claim at that point; a clean run at
        every draw is not evidence the other way, only the absence of
        a witness.
    """
    rng = random.Random(0)
    rounds = 1 if len(facts.params) == 1 else draws
    executed = 0
    for _ in range(rounds):
        args = _synth_other_params(fn, facts, target, domain, rng)
        executed += 1
        try:
            with _pinned_float_env():
                out = _call_with_target(fn, facts, target, args, value)
        except Exception as exc:
            return f"raised {exception_name(exc)}", executed
        what = failure(out) if failure is not None else None
        if what is not None:
            return what, executed
    return None, executed


def _leading_literal(text: str) -> tuple:
    """Intent:
        `(True, value, length)` for the longest prefix of `text` that
        reads as a Python literal (`ast.literal_eval`, never `eval`;
        `nan`, `inf` and `-inf` as floats), ends at a space, comma,
        colon, semicolon or the end of the text, and does not end with a
        comma; `(False, None, 0)` when none does.
    """
    import ast
    found = (False, None, 0)
    for end in range(1, min(len(text), 4096) + 1):
        if end < len(text) and text[end] not in " ,:;":
            continue
        chunk = text[:end].strip()
        if chunk.endswith(","):
            # a comma separates coordinates; a tuple is written in brackets
            continue
        if chunk in ("nan", "inf", "-inf"):
            found = (True, float(chunk), end)
            continue
        try:
            found = (True, ast.literal_eval(chunk), end)
        except Exception:
            continue
    return found


def _text_witness_value(cx: str, target: str):
    """Intent:
        The value a family's text witness gives `target`: the literal
        (`_leading_literal`) after a leading `<target> = ` (`s = 'é'
        (LATIN SMALL LETTER E WITH ACUTE, Ll) raised ...`). `(False,
        None)` when the text does not start so or no literal follows;
        `(True, value)` otherwise.
    """
    import re
    m = re.match(rf"\s*{re.escape(target)}\s*=\s*", cx or "")
    if m is None:
        return False, None
    read, value, _length = _leading_literal(cx[m.end():])
    return (True, value) if read else (False, None)


def _text_witness_point(cx: str, params) -> "dict | None":
    """Intent:
        The point a family's text witness names, `{parameter: value}`,
        each value a literal (`_leading_literal`): the leading
        `p = v, q = w` pairs, or a leading call written with keyword
        arguments (`f(a=1, name='é') raises E`). Only names in `params`
        are read; None when the text starts with neither form.
    """
    import ast
    import re
    text = (cx or "").strip()
    call = re.match(r"[A-Za-z_][\w.]*\(", text)
    if call is not None:
        for close in [i for i, ch in enumerate(text) if ch == ")"]:
            try:
                node = ast.parse(text[:close + 1], mode="eval").body
            except SyntaxError:
                continue
            if not isinstance(node, ast.Call) or node.args \
                    or any(k.arg is None for k in node.keywords):
                return None
            named: dict = {}
            for k in node.keywords:
                try:
                    named[k.arg] = ast.literal_eval(k.value)
                except Exception:
                    return None
            return {k: v for k, v in named.items() if k in params} or None
        return None
    point: dict = {}
    pos = 0
    while True:
        m = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*").match(text, pos)
        if m is None or m.group(1) not in params or m.group(1) in point:
            break
        read, value, length = _leading_literal(text[m.end():])
        if not read:
            return None
        point[m.group(1)] = value
        pos = m.end() + length
        sep = re.compile(r"\s*,\s*").match(text, pos)
        if sep is None:
            break
        pos = sep.end()
    return point or None


def _declared_type_admits(fn, facts, param: str, value) -> bool:
    """Intent:
        Whether `value` is of the kind `param` is declared to take: a
        number for a numeric parameter (a bool only for a bool one), a
        string for a string one, a list or tuple for a sequence, an
        instance of the annotation's class for any other parameter
        annotated with a plain class; any value for a parameter with no
        reading of its kind.
    """
    kind = (facts.param_kinds or {}).get(param, "unknown")
    if kind in ("scalar", "int", "complex"):
        return isinstance(value, numbers.Number) and not isinstance(value, bool) \
            and (kind != "int" or float(value).is_integer())
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    if kind in SEQUENCE_KINDS:
        return isinstance(value, (list, tuple))
    try:
        annotation = inspect.signature(fn).parameters[param].annotation
    except (TypeError, ValueError, KeyError):
        return True
    if isinstance(annotation, type) and annotation is not inspect.Parameter.empty:
        return isinstance(value, annotation)
    return True


def _named_exceptions(cx: str) -> frozenset:
    """The exception names a witness says the call raised (`raised E`,
    `raises E`)."""
    import re
    return frozenset(re.findall(r"\brais(?:ed|es)\s+([A-Za-z_][\w.]*)", cx or ""))


def _witness_run_refusal(fn) -> "str | None":
    """Intent:
        Why a family's text witness is not run against `fn`, or None
        when it may be: the one place that decides whether a witness
        run goes ahead. Every witness that reaches it is run today.
    """
    return None


def _ran_text_witness(fn, facts, target: str, cx: str, domain: "dict | None",
                      outside_domain: bool = False) -> tuple:
    """Intent:
        Run a family's text witness through the call, as `(meta, why)`:
        the record meta of the executed run and None when it reproduces
        the witness, else None and why it did not, each reason starting
        "not run" or saying what the run found.

        The point is read from the text as literals only
        (`_text_witness_point`, never evaluated) and must give every
        parameter of the function a value. Each value must be of its
        parameter's declared kind (`_declared_type_admits`) and inside
        the claim's bound, unless the family tries values outside it
        (`outside_domain`), and the point must lie inside the claim's
        premises (`_admitted`). The text must name the exception the
        call raised (`_named_exceptions`). Where `_witness_run_refusal`
        allows it, `fn`, the function the family was handed, is called
        once at the point in the checking process, as the probe calls
        it; the run reproduces the witness when the call raises an
        exception the text names.
    """
    named = _named_exceptions(cx)
    params = list(facts.params or ())
    point = _text_witness_point(cx, params)
    if point is None:
        return None, ("not run: the witness's value is not a literal "  # :draft
                      "for a parameter of f")
    missing = [p for p in params if p not in point]
    if missing:
        return None, (f"not run: the witness gives no value for "  # :draft
                      f"{', '.join(missing)}")
    if not named:
        return None, "not run: the witness names no exception the call raised"  # :draft
    from .domain import domain_contains
    for p in params:
        if not _declared_type_admits(fn, facts, p, point[p]):
            return None, (f"not run: the witness's value for {p} is not of "  # :draft
                          f"the kind {p} is declared to take")
        bound = (domain or {}).get(p)
        if bound is None or (outside_domain and p == target):
            continue
        try:
            inside = bool(domain_contains(point[p], bound))
        except Exception:
            inside = False
        if not inside:
            return None, (f"not run: the witness's value for {p} is not "  # :draft
                          f"inside the claim's domain")
    if not _admitted(dict(point)):
        return None, "not run: the witness is outside the claim's premises"  # :draft
    refused = _witness_run_refusal(fn)
    if refused is not None:
        return None, f"not run: {refused}"  # :draft
    call_args, call_kwargs = call_arguments(fn, params, dict(point))
    raised = None
    try:
        with _pinned_float_env():
            _exits.call(fn, *call_args, **call_kwargs)
    except Exception as exc:
        raised = exception_name(exc)
    if raised is None:
        return None, "run, and the call returned"  # :draft
    if raised not in named and raised.rsplit(".", 1)[-1] not in named:
        return None, f"run, and the call raised {raised}"  # :draft
    return {"mathema.witness_executed": True,
            "mathema.corroboration": "reproduced"}, None


def _uncorroborated_family_disproof(sketch: str, why: str,
                                    reason: "str | None" = None):
    """Intent:
        A family's structural disproof that no executed call
        reproduced, as it may be reported: `undecided`, carrying the
        corroboration flag every uncorroborated disproof carries, and
        `reason` as `mathema.corroboration_reason` when given.
    """
    from .symbolic import ProofResult
    meta = {"mathema.corroboration": "uncorroborated"}
    if reason is not None:
        meta["mathema.corroboration_reason"] = reason
    return ProofResult(
        "undecided",
        sketch=f"{sketch}; derive found a disproof but {why}, and a "
               f"falsification needs a run of the code that shows it",
        meta=meta)


def _unwitnessed_family_disproof(sketch: "str | None"):
    """Intent:
        A family's disproof that names no witness, as it may be
        reported: the uncorroborated `undecided`
        (`_uncorroborated_family_disproof`), its reason
        `corroboration.NO_WITNESS`.
    """
    from .corroboration import NO_WITNESS
    return _uncorroborated_family_disproof(
        sketch or "the family disproved the claim", NO_WITNESS, reason=NO_WITNESS)


def _pole_exclusion_proof(fn, facts, domain: dict, params,
                          proven_sketch: str):
    """Intent:
        The pole-vs-declared-domain containment proof both pole-hazard
        derive routes share: when any of `params` has a pole provably
        inside its own bound, the real function is called there
        (`_witnessed_pole`), proven with `proven_sketch` when every
        checked parameter's poles are provably excluded, None when
        nothing was checkable or any containment was undecided.

    Notes:
        Fast-path only (direct lift() critical points, the same
        restriction _affine_hint()/the default probe battery already
        use), deliberately not extensive, so an ordinary check()
        call pays no extra cost by default. A parameter with no
        discovered poles, or a bound that isn't a plain interval,
        contributes nothing rather than deciding anything.
    """
    from .symbolic import ProofResult
    try:
        points = _points_for_probe(fn, facts, domain, extensive=False)
    except Exception:
        return None
    poles_by_var = _poles_by_var(points)
    checked_any = False
    for p in params:
        bounds = domain.get(p)
        poles = poles_by_var.get(p)
        if not poles or not isinstance(bounds, tuple):
            continue
        checked_any = True
        verdict, contained = _pole_safety(bounds, poles)
        if verdict == "falsified":
            return _witnessed_pole(fn, facts, domain, p, contained[0])
        if verdict == "undecided":
            return None
    if not checked_any:
        return None
    return ProofResult("proven", sketch=proven_sketch)


def _certified_pole(fn, facts, domain: dict, param: str, pole_text: str):
    """Intent:
        The pole `param = pole_text` as an exact witness: `disproven`,
        with the certificate as `mathema.witness_certified`, when a
        region of the body where it has no value at a zero (a divisor,
        `Eq(x*x - 2, 0)`, or a call's no-value region, `Eq(cos(x), 0)`
        for tan) over `param` alone is zero at the pole exactly and
        interval arithmetic certifies a zero there inside the domain,
        independently of the solver that found it. None otherwise.
    """
    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .symbolic import ProofResult
    from .symbolic._partiality import NO_VALUE, partiality_walk
    from .symbolic._prove import _certified_guard
    try:
        pole = sympy.sympify(pole_text)
        guards, _unread = partiality_walk(fn, facts, domain)
    except TimeoutError:
        raise
    except Exception:
        return None
    for guard, exc in guards:
        if exc not in ("ZeroDivisionError", NO_VALUE):
            continue
        # the zero itself, and the path condition reaching the operation
        parts = list(guard.args) if isinstance(guard, sympy.And) else [guard]
        zeros = [c for c in parts if isinstance(c, sympy.Eq)]
        if len(zeros) != 1:
            continue
        cond = zeros[0]
        free = list(cond.free_symbols)
        if len(free) != 1 or str(free[0]) != param \
                or guard.free_symbols != cond.free_symbols:
            continue
        sym = free[0]
        try:
            zero = _with_timeout(
                lambda c=cond, s=sym, g=guard: sympy.simplify(
                    (c.lhs - c.rhs).subs(s, pole)) == 0
                and all(bool(p.subs(s, pole)) is True
                        for p in (g.args if isinstance(g, sympy.And) else ())
                        if p is not c),
                FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            continue
        except Exception:
            continue
        if not zero:
            continue
        text = _certified_guard(cond, {sym: pole}, {param: sym}, domain)
        if text is not None:
            return ProofResult(
                "disproven",
                sketch=f"{param} = {pole_text} is a pole inside the "
                       f"declared domain; {text}",
                counterexample=f"{param} = {pole_text}",
                meta={"mathema.witness_certified": text,
                      "mathema.witness_point": {param: pole_text},
                      "mathema.witness_raises": "no value"})
    return None


def _witnessed_pole(fn, facts, domain: dict, param: str, pole_text: str):
    """Intent:
        The pole-containment disproof as it may be reported: the real
        function is called at the pole's machine spelling; a raise or
        a non-finite return there is `disproven` with that executed
        witness, anything else is the uncorroborated `undecided`.

    Notes:
        An irrational pole (sqrt(2)) has no exact float spelling, so
        the call lands beside it, where the code may well return a
        large finite value: the pole exists in exact arithmetic and
        floating point does not reproduce it. It is then `disproven` by
        its exact witness when interval arithmetic certifies that a
        divisor of the body, or a no-value region of a call it makes,
        is zero there (`_certified_pole`), as `is_defined` certifies the
        same point; otherwise the uncorroborated `undecided`, with a
        reason saying so.
    """
    import sympy
    from .hazards import _admitted_spelling
    from .symbolic import ProofResult
    sketch = f"{param} = {pole_text} is a pole inside the declared domain"
    try:
        value = _admitted_spelling(float(sympy.sympify(pole_text)),
                                   domain.get(param))
    except Exception:
        value = None
    if value is None:
        certified = _certified_pole(fn, facts, domain, param, pole_text)
        if certified is not None:
            return certified
        return _uncorroborated_family_disproof(
            sketch, f"the pole {pole_text} is not a value a float can "
                    f"hold inside the domain, so the code could not be "
                    f"run there")
    what, executed = _executed_family_witness(
        fn, facts, param, value, domain, failure=_raise_or_nonfinite)
    if what is None:
        certified = _certified_pole(fn, facts, domain, param, pole_text)
        if certified is not None:
            return certified
        from .corroboration import (EXACT_ARITHMETIC_ONLY,
                                    EXACT_ARITHMETIC_ONLY_NOTE)
        return _uncorroborated_family_disproof(
            sketch, f"{EXACT_ARITHMETIC_ONLY_NOTE}: the call at "
                    f"{param} = {value!r} returned a finite value "
                    f"({executed} call(s) made)",
            reason=EXACT_ARITHMETIC_ONLY)
    spelled = (f"{param} = {value!r}" if pole_text == repr(value)
               else f"{param} = {value!r} (the pole {pole_text})")
    return ProofResult(
        "disproven", sketch=sketch,
        counterexample=f"{spelled} {what}",
        meta={"mathema.corroboration": "reproduced",
              "mathema.witness_executed": True})


def _accuracy_probe(fn, facts, cj, domain: dict, rng: random.Random,
                    trials: int):
    """Intent:
        Empirical half of is_numerically_stable: at each corner of the
        domain and at sampled points, compare the float result of the
        call with the exact value of the function's mathematics
        (`f.exact_value`, each float argument read as the exact binary
        number it is), within the computation allowance
        (`_allowance.allowance`: the claim tolerance, else the default
        rule against the exact value). The first point
        past it is the witness, with its exact and float values. A point
        where the call raises, returns no finite number, or the
        mathematics has no value is no trial (another family's
        question), and the note counts them by reason; with no exact
        form at all, or no point that allowed a comparison, the verdict
        is unknown.
    """
    import inspect
    import itertools

    from .f import _is_nonfinite, exact_value
    from .gates import _fmt_point
    body = inspect.unwrap(fn)
    names = list(facts.params)
    if not names or any(facts.param_kinds.get(p) in SEQUENCE_KINDS
                        for p in names):
        return ("unknown", 0, "accuracy against the exact value is read "
                "for scalar parameters only")
    if not any(facts.param_kinds.get(p) in ("scalar", "int", "complex")
               for p in names):
        return ("unknown", 0, "accuracy against the exact value is read "
                "for a number computed from numbers, and no parameter "
                "holds a number")
    if exact_value(body, *[1.0] * len(names)) is None \
            and exact_value(body, *[0.5] * len(names)) is None:
        return ("unknown", 0, "the body has no exact form to compare the "
                "float result with")
    corners = []
    ends = [_interval_ends((domain or {}).get(p)) for p in names]
    if all(e is not None for e in ends):
        corners = [dict(zip(names, combo))
                   for combo in itertools.product(*[(lo, hi)
                                                    for lo, hi in ends])]
    state = {"i": 0}
    missed = {"raised": 0, "non-finite": 0, "no exact value": 0}

    def trial(args):
        values = dict(zip(names, args))
        if state["i"] < len(corners):
            values = corners[state["i"]]
            state["i"] += 1
        else:
            values[names[0]] = _synth(facts.param_kinds.get(names[0],
                                                          "unknown"),
                                      rng, (domain or {}).get(names[0]))
        point = [values[p] for p in names]
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               for v in point):
            return None
        try:
            call_args, call_kwargs = call_arguments(fn, names, values)
            with _pinned_float_env():
                out = _exits.call(fn, *call_args, **call_kwargs)
        except Exception:
            missed["raised"] += 1
            return None
        if isinstance(out, bool) or not isinstance(out, (int, float)) \
                or _is_nonfinite(out):
            missed["non-finite"] += 1
            return None
        exact = exact_value(body, *point)
        if exact is None:
            missed["no exact value"] += 1
            return None
        from ._allowance import allowance
        allowed = allowance(float(exact), cj.tolerance)
        if abs(out - exact) <= allowed:
            return True
        return (f"{_fmt_point(values, names)}: exact {float(exact)!r}, "
                f"float {out!r}, apart by {float(abs(out - exact)):.3g}, "
                f"past the allowance {float(allowed):.3g}")

    verdict, checked, cx = _probe_trials(fn, facts, names[0], domain, rng,
                                         max(trials, len(corners)), trial)
    said = {"raised": "where f raised", "non-finite":
            "where f returned a non-finite value",
            "no exact value": "with no exact value"}
    counts = ", ".join(f"{n} {said[why]}" for why, n in missed.items() if n)
    if checked == 0:
        return ("unknown", 0, "no point allowed a comparison"
                + (f" ({counts})" if counts else ""))
    if not counts:
        return verdict, checked, cx
    return (verdict, checked, cx,
            {"mathema.caveat": f"points not compared: {counts}"})


def _is_numerically_stable_derive(fn, facts, lhs_src: str, rhs_src: str,
                               relation: str, domain: dict | None = None,
                               tolerance: float | None = None):
    """Structural half of is_numerically_stable: decline. Whether the
    float result is accurate is a fact about one computation, settled
    by executing it (`_accuracy_probe`)."""
    return None


# --- is_number_set_safe[param]: a declared-domain parameter fed into a
# real math function whose own domain is narrower than sympy's symbolic
# generalization (factorial/gamma/lgamma need an integer or positive
# argument; sqrt/log/asin/acos need a non-negative/positive/[-1,1]
# argument respectively), proven/falsified/undecided per the same
# "conservative, honest, never a false certainty" standard
# _is_numerically_stable_derive already holds itself to. -----------------

def _piece_bounds(piece):
    """(lo, hi) for a plain interval-shaped piece (a tuple, `Interval`
    included since it's a tuple subclass) as plain floats, or `None`
    for a frozenset piece (checked value-by-value instead) or anything
    that doesn't convert to two numbers."""
    if isinstance(piece, tuple) and not isinstance(piece, frozenset) and len(piece) == 2:
        try:
            return float(piece[0]), float(piece[1])
        except (TypeError, ValueError):
            return None
    return None


def _in_safe_range(lo: float, hi: float, safe_lo, safe_lo_incl, safe_hi,
                   safe_hi_incl, closed_lo: bool = True,
                   closed_hi: bool = True) -> bool:
    """Whether the piece from lo to hi lies inside the safe range: an
    end the safe range excludes may be met only by an open end of the
    piece, which excludes it too."""
    lo_ok = lo > safe_lo or (lo == safe_lo and (safe_lo_incl or not closed_lo))
    hi_ok = hi < safe_hi or (hi == safe_hi and (safe_hi_incl or not closed_hi))
    return lo_ok and hi_ok


def _domain_pieces(dom):
    """Every concrete (lo, hi)-shaped piece (or frozenset of explicit
    values) dom restricts values to, as a plain list, bare "Z"/"N"
    and no domain declared at all are each expanded to the one
    unbounded-or-half-bounded interval they represent (per
    declared-schema.md, "Domain is a claim field": an unstated domain
    asserts everywhere, not nothing, so `None` is (-inf, inf), not an
    empty/unknown domain). A `Domain` object contributes every one of
    its own pieces (or its own bare-type equivalent, if it states a
    type with no further pieces)."""
    if dom is None or dom == "Z":
        return [(-math.inf, math.inf)]
    if dom == "N":
        return [(0.0, math.inf)]
    if isinstance(dom, frozenset):
        return [dom]
    if isinstance(dom, tuple):
        return [dom]
    if isinstance(dom, Domain):
        if dom.pieces:
            return list(dom.pieces)
        return [(0.0, math.inf)] if dom.base_type == "N" else [(-math.inf, math.inf)]
    return []


def _range_piece_verdict(name: str, piece) -> str:
    """proven/falsified/undecided for one domain piece against name's
    own safe range. No "partially safe" middle ground: a piece that
    only partially overlaps the safe range still contains a real
    counterexample (e.g. sqrt over [-5, 5] includes -3), so that's a
    real falsification, not merely undecided, the claim asserts the
    *entire* piece is safe. "undecided" is reserved for a piece this
    can't evaluate numerically at all."""
    safe_lo, safe_lo_incl, safe_hi, safe_hi_incl = _SAFE_RANGE[name]
    if isinstance(piece, frozenset):
        try:
            values = [float(v) for v in piece]
        except (TypeError, ValueError):
            return "undecided"
        return ("proven" if all(_in_safe_range(v, v, safe_lo, safe_lo_incl, safe_hi, safe_hi_incl)
                                for v in values) else "falsified")
    bounds = _piece_bounds(piece)
    if bounds is None:
        return "undecided"
    lo, hi = bounds
    return ("proven" if _in_safe_range(
                lo, hi, safe_lo, safe_lo_incl, safe_hi, safe_hi_incl,
                getattr(piece, "closed_lo", True),
                getattr(piece, "closed_hi", True))
            else "falsified")


def _combine_piece_verdicts(verdicts: list) -> str:
    """A domain is a union of its pieces: one falsified piece means a
    real counterexample exists somewhere in the domain (falsified wins
    outright, regardless of what any other piece says); otherwise any
    piece this couldn't evaluate makes the whole domain undecided;
    only when every piece is provably safe is the whole domain proven."""
    if any(v == "falsified" for v in verdicts):
        return "falsified"
    if any(v == "undecided" for v in verdicts):
        return "undecided"
    return "proven"


def _factorial_verdict(dom) -> str:
    """proven/falsified/undecided for whether dom guarantees a
    non-negative *integer*; factorial's own requirement is stricter
    than the other five (a range alone isn't enough: sympy's
    continuous gamma-based generalization accepts any real, but real
    math.factorial raises for a non-integer just as surely as for a
    negative one), so this doesn't reuse _range_piece_verdict at all."""
    if dom is None or dom == "Z":
        return "falsified"   # unbounded/no domain: a negative integer
                             # counterexample always exists in either
    if dom == "N":
        return "proven"
    if isinstance(dom, frozenset):
        try:
            values = [float(v) for v in dom]
        except (TypeError, ValueError):
            return "undecided"
        return "proven" if all(v >= 0 and v.is_integer() for v in values) else "falsified"
    if isinstance(dom, tuple):
        bounds = _piece_bounds(dom)
        if bounds is None:
            return "undecided"
        lo, hi = bounds
        # a non-degenerate continuous range always contains a
        # non-integer real (or is entirely negative), either way a
        # real counterexample exists; only a single integer point is safe.
        return "proven" if lo == hi and lo >= 0 and lo.is_integer() else "falsified"
    if isinstance(dom, Domain):
        if dom.base_type == "N":
            return "proven"   # N alone guarantees non-negative integers
                              # regardless of any further pieces/exclusions
        integer_spaced = dom.base_type == "Z"
        pieces = dom.pieces or ((-math.inf, math.inf),)
        verdicts = []
        for piece in pieces:
            if isinstance(piece, frozenset):
                try:
                    values = [float(v) for v in piece]
                except (TypeError, ValueError):
                    verdicts.append("undecided")
                    continue
                verdicts.append("proven" if all(v >= 0 and v.is_integer() for v in values)
                               else "falsified")
                continue
            bounds = _piece_bounds(piece)
            if bounds is None:
                verdicts.append("undecided")
                continue
            lo, hi = bounds
            if integer_spaced:
                # a Z-typed piece only ever samples the integers inside
                # it, so lo >= 0 alone is enough, no degenerate-point
                # requirement the way a continuous R piece needs.
                verdicts.append("proven" if lo >= 0 else "falsified")
            else:
                verdicts.append("proven" if lo == hi and lo >= 0 and lo.is_integer()
                               else "falsified")
        return _combine_piece_verdicts(verdicts)
    return "undecided"


def _check_restricted_domain(name: str, dom) -> str:
    """Intent:
        "proven"/"falsified"/"undecided" for whether dom (a claim's own
        declared domain bound for one parameter) is safe for a call to
        the math function named name.

    Notes:
        factorial gets its own dedicated check (_factorial_verdict);
        it needs an integer *type* guarantee, not just a range, unlike
        every other name. Every other name here reduces to "is dom a
        subset of this function's own safe range" (its `_SAFE_RANGE`
        row) via _domain_pieces/_range_piece_verdict/
        _combine_piece_verdicts, the same three-step shape whichever
        name it is.
    """
    if name == "factorial":
        return _factorial_verdict(dom)
    return _combine_piece_verdicts([_range_piece_verdict(name, p) for p in _domain_pieces(dom)])


def _is_number_set_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                            relation: str, domain: dict | None = None,
                            tolerance: float | None = None):
    """Intent:
        A derive-route check for is_number_set_safe[param]: proven when
        param's own declared domain is safe for every restricted-domain
        math function it's actually passed to in fn's body, disproven
        when provably unsafe for at least one, undecided otherwise
        (falling through to _builtin_probe's edge trials on
        route="best").

    Notes:
        rhs_src/relation/tolerance are unused (this doesn't reason
        about the claim's own algebraic text, only fn's restricted-
        domain calls against the declared domain), kept for protocol
        uniformity with every other derive-route family. `lhs_src` is
        param itself: grammar.parse_domain_safety() parses
        "is_number_set_safe(param)" straight into
        `Conjecture(lhs=param, relation="is_number_set_safe", rhs="")`, no
        f(...) wrapper and no name-parsing needed here.
    """
    from .symbolic import ProofResult
    param = lhs_src
    names = _restricted_domain_targets(fn, facts).get(param)
    if not names:
        return None
    domain = domain or {}
    dom = domain.get(param)
    verdicts = {name: _check_restricted_domain(name, dom) for name in names}
    if any(v == "falsified" for v in verdicts.values()):
        # a domain-vs-range violation is an INFERENCE about what the
        # bare builtin call would do, not an established fact about
        # this code, a body that guards or clamps before the call
        # proves the inference wrong. The code is the arbiter: decline
        # here and let the trials at the admitted edge values decide
        # (an unguarded body falsifies there with a real witness; a
        # guarding body holds), unless the body's own guard provably
        # keeps the call inside its number set
        return _working_number_set_proof(fn, facts, param, names, domain)
    if all(v == "proven" for v in verdicts.values()):
        return ProofResult("proven",
                           sketch=f"{param}'s declared domain is safe for "
                                  f"{', '.join(sorted(names))}")
    return _working_number_set_proof(fn, facts, param, names, domain)


def _working_number_set_proof(fn, facts, param: str, names, domain: dict):
    """Intent:
        is_number_set_safe[param] over the working domain: proven when
        the raise-region walk reads the whole body and every region
        where one of its calls leaves its number set misses the domain,
        each region conditioned on the path that reaches the call (so a
        guard raising first cuts it out, decision A). None otherwise.
    """
    from .conjecture import guard_cut_texts
    from .symbolic import ProofResult
    from .symbolic._partiality import partiality_walk
    from .symbolic._proof_support import _relational_truth_over_domain
    if not domain or param not in domain:
        return None
    from .symbolic._partiality import _integer_bound
    if any(facts.param_kinds.get(p) == "int"
           and not _integer_bound(domain.get(p)) for p in facts.params):
        # the walk reads an int-annotated parameter as an integer, but a
        # real domain is drawn and called with non-integers too
        return None
    opaque: list = []
    try:
        guards, unread = partiality_walk(fn, facts, domain,
                                         opaque_out=opaque)
    except TimeoutError:
        raise
    except Exception:
        return None
    if unread:
        return None
    for cond, _exc in guards:
        symbols = {str(s): s for s in cond.free_symbols}
        if param not in symbols:
            continue
        if not all(name in domain for name in symbols):
            return None
        try:
            if _relational_truth_over_domain(cond, domain, symbols) is not False:
                return None
        except Exception:
            return None
    cuts = guard_cut_texts(fn, facts)
    return ProofResult(
        "proven",
        sketch=f"every call reading {param} stays inside its number set "
               f"over the working domain ({', '.join(sorted(names))})"
               + (f"; f's own guard raises where {' or '.join(cuts)}, "
                  f"which cuts the working domain" if cuts else ""))


def _is_pole_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                         relation: str, domain: dict | None = None,
                         tolerance: float | None = None):
    """Intent:
        A derive-route check for is_pole_safe[param]: proven when
        param's own declared domain provably excludes every pole of fn
        found for it, disproven when one is provably inside and the
        executed call there fails, undecided otherwise (falling through to _pole_probe's admitted-pole
        trials on route="best").

    Notes:
        rhs_src/relation/tolerance are unused, kept for protocol
        uniformity with every other derive-route family (see
        _is_number_set_safe_derive's own note on why). `lhs_src` is param
        itself. The containment reasoning is the shared
        _pole_exclusion_proof, restricted to this one parameter.
    """
    param = lhs_src
    domain = domain or {}
    if not isinstance(domain.get(param), tuple):
        return None
    result = _pole_exclusion_proof(
        fn, facts, domain, [param],
        proven_sketch=f"the declared domain for {param} excludes every "
                      f"pole of {facts.name} that mathema found (pole discovery "
                      f"is the fast-path search; the containment itself "
                      f"is exact)")
    if result is not None and result.status == "disproven":
        return result
    inside, settled = _guard_poles(fn, facts, domain, param)
    if inside:
        return _witnessed_pole(fn, facts, domain, param, inside[0])
    if result is not None and result.status == "proven" and not settled:
        return None
    return result


def _guard_poles(fn, facts, domain: dict, param: str) -> tuple:
    """Intent:
        `(inside, settled)`: the points of `param`'s declared interval
        where the body's raise-region reading puts an isolated point
        with no value over `param` alone (a divisor's zero, `x*x - 2 ==
        0`, or a call's no-value point, `cos(x) == 0` for tan), as exact
        texts, and whether every such region was solved. The same
        regions `is_defined` reads, so the two families name the same
        poles.
    """
    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .domain import bound_to_sympy_set
    from .symbolic._partiality import NO_VALUE, partiality_walk
    try:
        guards, _unread = partiality_walk(fn, facts, domain)
        region = bound_to_sympy_set(domain[param])
    except TimeoutError:
        raise
    except Exception:
        return [], False
    inside: list = []
    settled = True
    for guard, exc in guards:
        if exc not in ("ZeroDivisionError", NO_VALUE):
            continue
        parts = list(guard.args) if isinstance(guard, sympy.And) else [guard]
        zeros = [c for c in parts if isinstance(c, sympy.Eq)]
        free = list(guard.free_symbols)
        if len(zeros) != 1 or len(free) != 1 or str(free[0]) != param:
            continue
        cond, sym = zeros[0], free[0]
        try:
            roots = _with_timeout(
                lambda c=cond, v=sym: sympy.solveset(c, v, region),
                FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            settled = False
            continue
        except Exception:
            settled = False
            continue
        if roots is sympy.S.EmptySet:
            continue
        if not isinstance(roots, sympy.FiniteSet):
            settled = False
            continue
        for r in sorted(roots, key=lambda r: float(r)):
            # the operation is reached at the root only where the path
            # condition holds there
            reached = [bool(c.subs(sym, r)) if c.subs(sym, r) in
                       (sympy.true, sympy.false) else None
                       for c in parts if c is not cond]
            if None in reached:
                settled = False
            elif all(reached) and str(r) not in inside:
                inside.append(str(r))
    return inside, settled


def _hazard_value_probe(fn, facts, cj, domain: dict, rng: random.Random,
                        trials: int, candidates: list, describe):
    """Intent:
        The empirical core the pole/numeric probe halves share: cycle
        the in-domain hazard candidates for the claim's own parameter
        (every other parameter freshly sampled) and demand a clean,
        finite return at each, a raise or a non-finite result at an
        admitted point is the counterexample, described by
        `describe(value, what_happened)`.

    Notes:
        Candidates are already filtered to the declared domain by the
        caller: everything tried here is a point the domain admits, so
        a failure is the claim's own falsification, never an
        out-of-domain artifact. A call the function's own guard rejects
        (`deliberate_raise`) is outside its working domain and no trial.
        A non-numeric return (a tuple, a
        sequence) is out of scope for a numeric-hazard trial and
        passes. Declines (None) when the claim names no real scalar
        parameter or no candidate survives the domain filter;
        sampling has nothing hazard-informed to say then.
    """
    target = cj.lhs
    if target not in facts.params:
        return None
    if facts.param_kinds.get(target) in SEQUENCE_KINDS:
        return None
    if not candidates:
        return None
    state = {"idx": 0}

    def trial(args):
        value = candidates[state["idx"] % len(candidates)]
        state["idx"] += 1
        try:
            with _pinned_float_env():
                out = _call_with_target(fn, facts, target, args, value)
        except Exception as exc:
            from .conjecture import deliberate_raise
            if deliberate_raise(exc, fn):
                # the function's own guard rejects the call: the point is
                # outside its working domain, no trial (decision A)
                return None
            return describe(value, f"raised {exception_name(exc)}")
        try:
            as_float = float(out)
        except (TypeError, ValueError):
            return True
        if as_float != as_float or math.isinf(as_float):
            return describe(value, f"returned {out!r}")
        return True

    rounds = max(len(candidates), min(trials, len(candidates) * 4))
    return _probe_trials(fn, facts, target, domain, rng, rounds, trial)


def _pole_probe(fn, facts, cj, domain: dict, rng: random.Random,
                trials: int):
    """Empirical half of is_pole_safe[param]: trials at every
    discovered pole location the declared domain actually admits, and
    at in-domain approach points just beside each pole. A raise or a
    non-finite return at an admitted point falsifies with that
    witness; a clean run holds (n); sampling can witness a reachable
    pole, never prove absence, so avoidance stays derive's alone."""
    from .hazards import _admitted_spelling, hazard_points
    from .probing import _nonpositive_integer_in
    target = cj.lhs
    if target not in facts.params:
        return None
    from .hazards import not_a_number
    reason = not_a_number(facts, target, "is_pole_safe")
    if reason is not None:
        return ("unknown", 0, reason)
    bounds = domain.get(target)

    candidates: list = []
    for pt in hazard_points(fn, facts, domain, kinds=["pole"]):
        if pt.param != target:
            continue
        if pt.value is None:
            if pt.at == "non-positive integers":
                # gamma/loggamma's infinite pole class: the concrete
                # non-positive integer the bound admits, if any
                k = 0 if bounds is None else _nonpositive_integer_in(bounds)
                if k is not None and k is not False:
                    spelled = _admitted_spelling(float(k), bounds)
                    if spelled is not None:
                        candidates.append(spelled)
            continue
        scale = max(1.0, abs(pt.value))
        for cand in (pt.value,
                     pt.value - 1e-3 * scale, pt.value + 1e-3 * scale,
                     pt.value - 1e-6 * scale, pt.value + 1e-6 * scale):
            spelled = _admitted_spelling(cand, bounds)
            if spelled is not None and spelled not in candidates:
                candidates.append(spelled)
    return _hazard_value_probe(
        fn, facts, cj, domain, rng, trials, candidates,
        lambda value, what: (f"{target} = {_fmt_coordinate(value)} is admitted by the "
                             f"declared domain but sits at or beside a "
                             f"pole: the call {what}"))


def _examined_verdict(found: list, unread: list, clean: str,
                      effects=None, domain: dict | None = None):
    """Intent:
        The ProofResult of an examination: disproven at the first site
        found that is not in unreachable code (its sentence is the
        witness), undecided naming what could not be read, proven
        otherwise, saying what the examination established (`clean`)
        and naming each site found in a branch proven unreachable over
        `domain` (`_branch_unreachable_over`), with how it was shown.
    """
    from .symbolic import ProofResult
    reachable: list = []
    unreachable: list = []
    for site in found:
        guard = (effects.guards.get(site, ()) if effects is not None
                 else ())
        why = _branch_unreachable_over(guard, domain, effects)
        if why is None:
            reachable.append(site)
        else:
            unreachable.append((site, why))
    if reachable:
        witness = reachable[0].text
        return ProofResult("disproven", sketch=witness,
                           counterexample=witness)
    if unread:
        return ProofResult("undecided", sketch="; ".join(
            site.text for site in unread))
    assumes = sorted(getattr(effects, "assumes", ()) or ())
    return ProofResult("proven", sketch=f"examined from its source: the "
                                        f"function {clean}" + "".join(
                                            f"; the line where {site.text} "  # :draft
                                            f"is unreachable code over the "
                                            f"domain ({why})"
                                            for site, why in unreachable)
                       + "".join(f"; it assumes {a}" for a in assumes))


def _branch_unreachable_over(guard: tuple, domain: dict | None,
                             effects=None) -> "str | None":
    """Intent:
        How the branch around a site is shown unreachable over `domain`,
        or None when it is not. `guard` holds pairs of a condition's
        source and whether the site is in its body (True) or its else
        (False). The branch is unreachable when one condition is the
        constant that never takes it, or when one condition compares a
        single parameter with numeric literals (`_literal_test_region`),
        the reals where it takes the branch miss the interval the domain
        gives that parameter, and it does not take the branch at a
        missing value the bound admits either.

    Notes:
        The comparison is read from the condition's text, so it is
        about the argument only where the name holds the argument when
        the test runs: the parameter is one nothing in the function
        binds again (`Effects.fixed_params`), and the test stands in
        the function's own body, not in a function defined there
        (`Effects.own_tests`, `Effects.nested_tests`). A comparison of
        a float or an integer with a literal is exact in Python, so the
        reals decide it; a condition with arithmetic, another operator,
        a call or a second name is not read.
    """
    import ast as _ast

    import sympy
    for source, taken in guard or ():
        shown = source if taken else f"not ({source})"
        try:
            constant = _ast.literal_eval(source)
        except (ValueError, SyntaxError, TypeError):
            pass
        else:
            if bool(constant) != taken:
                return (f"its test `{source}` is the constant "  # :draft
                        f"{constant!r}, so the branch never runs")
            continue
        if not domain or effects is None:
            continue
        # :draft the rule: one parameter against numeric literals only
        if (source not in effects.own_tests
                or source in effects.nested_tests):
            continue
        read = _literal_test_region(source)
        if read is None:
            continue
        name, region = read
        if name not in effects.fixed_params:
            continue
        bounds = domain.get(name)
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                and all(isinstance(b, (int, float))
                        and not isinstance(b, bool) and b == b
                        for b in bounds)):
            continue
        lo, hi = (sympy.oo if b == math.inf else -sympy.oo if b == -math.inf
                  else _exact_rational(b) for b in bounds)
        if not taken:
            region = sympy.Complement(sympy.S.Reals, region)
        if sympy.Intersection(region, sympy.Interval(lo, hi)) \
                is not sympy.S.EmptySet:
            continue
        if _taken_at_a_missing_value(source, taken, name, bounds):
            continue
        return (f"`{shown}` holds nowhere in [{bounds[0]:g}, {bounds[1]:g}], "  # :draft
                f"solved exactly, nor at a missing value the domain admits")
    return None


def _literal_test_region(source: str) -> "tuple | None":
    """Intent:
        `(name, region)` for a condition built only from comparisons
        (`<`, `<=`, `>`, `>=`, `==`, `!=`) between the one bare name
        `name` and a numeric literal on either side, joined by `and`,
        `or` and `not`: `region` is the set of reals at which the
        condition is true, each literal taken at its exact value. None
        for any other condition.

    Notes:
        A literal is an integer or a finite float, with an optional
        sign; a chained comparison is not read.
    """
    import ast as _ast

    import sympy
    try:
        tree = _ast.parse(source, mode="eval").body
    except SyntaxError:
        return None
    names: set = set()

    def literal(node):
        sign = 1
        if isinstance(node, _ast.UnaryOp) and isinstance(
                node.op, (_ast.USub, _ast.UAdd)):
            sign = -1 if isinstance(node.op, _ast.USub) else 1
            node = node.operand
        if not (isinstance(node, _ast.Constant)
                and type(node.value) in (int, float)
                and math.isfinite(node.value)):
            return None
        return sign * _exact_rational(node.value)

    def region(node):
        if isinstance(node, _ast.BoolOp):
            parts = [region(v) for v in node.values]
            if any(p is None for p in parts):
                return None
            return (sympy.Intersection if isinstance(node.op, _ast.And)
                    else sympy.Union)(*parts)
        if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.Not):
            inner = region(node.operand)
            return None if inner is None else sympy.Complement(
                sympy.S.Reals, inner)
        if not (isinstance(node, _ast.Compare) and len(node.ops) == 1):
            return None
        left, op, right = node.left, node.ops[0], node.comparators[0]
        flipped = not isinstance(left, _ast.Name)
        if flipped:
            left, right = right, left
        value = literal(right)
        if not isinstance(left, _ast.Name) or value is None:
            return None
        names.add(left.id)
        kind = type(op)
        if flipped:
            kind = {_ast.Lt: _ast.Gt, _ast.LtE: _ast.GtE, _ast.Gt: _ast.Lt,
                    _ast.GtE: _ast.LtE}.get(kind, kind)
        if kind is _ast.Lt:
            return sympy.Interval.open(-sympy.oo, value)
        if kind is _ast.LtE:
            return sympy.Interval(-sympy.oo, value)
        if kind is _ast.Gt:
            return sympy.Interval.open(value, sympy.oo)
        if kind is _ast.GtE:
            return sympy.Interval(value, sympy.oo)
        if kind is _ast.Eq:
            return sympy.FiniteSet(value)
        if kind is _ast.NotEq:
            return sympy.Complement(sympy.S.Reals, sympy.FiniteSet(value))
        return None

    found = region(tree)
    if found is None or len(names) != 1:
        return None
    return names.pop(), found


def _taken_at_a_missing_value(source: str, taken: bool, name: str,
                              bounds) -> bool:
    """Intent:
        Whether the branch condition `source` takes the branch (its
        truth equal to `taken`) when `name` is one of the missing values
        `bounds` admits (`domain.admitted`, each realised): `nan < 10`
        is False, so the else of `x < 10` runs at nan. A condition that
        raises at a value does not take the branch there; one whose
        source cannot be compiled is taken.
    """
    from .domain import ABSENT, admitted, realise_sentinel
    absent, holes = admitted(bounds)
    values = [v for s in ([ABSENT] if absent else []) + list(holes)
              for v in realise_sentinel(s)]
    import ast
    from ._restricted_eval import evaluate
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError:
        return True
    for value in values:
        try:
            outcome = bool(evaluate(tree, {name: value}))
        except Exception:
            continue
        if outcome == taken:
            return True
    return False


def _is_state_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                          relation: str, domain: dict | None = None,
                          tolerance: float | None = None):
    """Intent:
        is_state_safe by examination (`_examine.examine`): falsified at
        the first write outside the call (the site is the witness),
        undecided with the reasons when something cannot be read, and
        proven when the body and every project function it reaches
        write nothing outside the call. A draw from a generator passed
        in is the caller's and is not a write.
    """
    from ._examine import examine, writes_at_defaults
    effects = examine(fn, _generator_parameter(fn, facts))
    # the default call is judged: a write that needs an argument the
    # caller passes (`out=` left at None) is not one it makes
    return _examined_verdict(writes_at_defaults(fn, effects),
                             [*effects.unknowns, *effects.unknown_writes],
                             "writes nothing outside the call",
                             effects, domain)


def _excluded_outside_domain_derive(fn, facts, lhs_src: str, rhs_src: str,
                                    relation: str, domain: dict | None = None,
                                    tolerance: float | None = None):
    """Intent:
        The structural half of excluded_outside_domain[param]: the
        function must raise on any input outside param's declared
        domain, and for a for_each param on each element outside it. Proven when the function is wrapped by
        @enforce_domain (values) or @enforce_dimensions (shape) covering
        this parameter, rejection by construction, the wrapper checks
        every call before the body runs, the wrapper being one those
        decorators built (`authoring._built_by_enforcement`), not any
        function carrying their attributes. An instance of a class of
        the parameter's union annotation (`float | Unset`) is let
        through whole; the row says so in its sketch and in its
        `mathema.excluded` meta (the domain as written, whether each
        element is checked, and `let_through`, the classes admitted
        whole), so the row states exactly what it excludes. isinstance
        decides what is an instance, and the sketch says so. Undecided (None) otherwise:
        the trials at concrete out-of-domain values decide empirically.

    Notes:
        This claim is never battery-suggested: it is DECLARED,
        explicitly, via the `excluding` keyword, or automatically by
        @enforce_domain or @enforce_dimensions itself (the decorator
        that makes it true also declares it). rhs_src/relation/tolerance
        kept for protocol uniformity.
    """
    from .symbolic import ProofResult
    param = lhs_src
    if _declared((domain or {}).get(param), "refusal"):
        return None
    from .authoring import _built_by_enforcement
    if not _built_by_enforcement(fn):
        # a function mathema's enforcement did not build checks nothing,
        # whatever attributes it carries
        return None
    enforced = getattr(fn, "__mathema_enforced_domain__", None)
    if enforced is not None and param in enforced:
        if not _enforced_inside(enforced[param], (domain or {}).get(param)):
            # the wrapper admits values outside the claim's domain, or
            # the two cannot be compared: the trials decide
            return None
        held = _enforced_likeness(fn).get(param)
        if held is not None and held[1]:
            checked = (f"refuses each element of {param} outside its "
                       f"declared domain")
        else:
            checked = f"checks {param} against its declared domain"
        aside = ""
        let_through = sorted(f"instance of {c.__name__}"
                             for c in (held[2] if held is not None else ()))
        if let_through:
            # an instance of a class of the union is let through whole;
            # the domain bounds the union's other members
            named = " or ".join(c.__name__ for c in held[2])
            aside = (f"; an instance of {named}, which the annotation's "
                     f"union admits, is let through; isinstance decides what "
                     f"is an instance of {named}, so a class whose "
                     f"__instancecheck__ or __subclasshook__ accepts any "
                     f"value lets any value through")
        from .domain import render_domain
        return ProofResult(
            "proven",
            sketch=f"rejection by construction: the enforce_domain "
                   f"wrapper {checked} before the body ever runs{aside}",
            meta={"mathema.excluded": {
                "domain": render_domain(enforced[param], ascii_mode=False),
                "each_element": bool(held is not None and held[1]),
                "let_through": let_through}})
    shaped = getattr(fn, "__mathema_enforced_dimensions__", None)
    if shaped is not None and param in shaped:
        from ._shapes import expected
        return ProofResult(
            "proven",
            sketch=f"rejection by construction: the enforce_dimensions "
                   f"wrapper checks {param}'s shape ({expected(shaped[param])}) "
                   f"before the body ever runs")
    return None


def _excluded_outside_likeness_derive(fn, facts, lhs_src: str, rhs_src: str,
                                      relation: str, domain: dict | None = None,
                                      tolerance: float | None = None):
    """Intent:
        excluded_outside_likeness[param]: every call whose argument for
        param is not of a likeness param takes (a number, a flag, text,
        a sequence or a mapping, as its declared domain and then its
        annotation say, with the coercions `authoring._COERCIONS` lists
        and None only where admitted) is refused before the body runs,
        except a missing value (`authoring._LIKENESS_EXEMPT`), which goes
        on to the domain and is refused only where the domain excludes
        the missing values.
        Proven when the function is the wrapper `enforce_domain` built
        with its likeness guard (`authoring._built_by_enforcement`) and
        that wrapper holds param (`__mathema_enforced_likeness__`);
        undecided (None) otherwise, which nothing runs the function to
        settle.

    Notes:
        rhs_src/relation/domain/tolerance kept for protocol uniformity.
    """
    from .authoring import (_LIKENESS_EXEMPT_WORDS, _built_by_enforcement,
                            _taken_words)
    from .symbolic import ProofResult
    param = lhs_src
    if not _built_by_enforcement(fn):
        return None
    held = (getattr(fn, "__mathema_enforced_likeness__", None) or {}).get(param)
    if held is None:
        return None
    likeness, for_each, classes = held
    return ProofResult(
        "proven",
        sketch=f"{param} takes {_taken_words(likeness, for_each, classes)}; the "
               f"enforce_domain wrapper refuses anything else before the "
               f"body runs, {_LIKENESS_EXEMPT_WORDS}",
        meta={"mathema.likeness": _likeness_record(likeness, for_each, classes)})


def _for_each_derive(fn, facts, lhs_src: str, rhs_src: str,
                           relation: str, domain: dict | None = None,
                           tolerance: float | None = None):
    """Intent:
        The derive half of for_each[param]: undecided (None), so
        the probe decides. What a body does to a collection depends on
        the container it is given (`2 * x` doubles each entry of a numpy
        array and repeats a list), which an expression lifted over a
        scalar symbol does not record.

    Notes:
        The parameters are kept for protocol uniformity.
    """
    return None


#: the lengths of the collections `_for_each_probe` always draws
_FOR_EACH_FORCED_LENGTHS = (0, 1)
#: the lengths it draws after them, in turn
_FOR_EACH_LENGTHS = (2, 3, 5, 8)


def _for_each_probe(fn, facts, cj, domain: dict, rng: random.Random,
                          trials: int):
    """Intent:
        The probe half of for_each[param]: f called once on a
        collection gives, at each position, what f gives called on that
        element alone, the other arguments unchanged. Collections are
        drawn with their elements from the parameter's declared domain,
        as a list, a tuple and, where numpy and pandas are installed, an
        array and a Series: the empty
        and the one-element collection first (forced), then the lengths
        `_FOR_EACH_LENGTHS` (generated). Each position is compared
        with `_missing_policy._same_output` (a missing value matches the
        same missing value). A result that is not a collection of the
        same length (`authoring._collection_elements`, a 0-d result
        being none), a position that
        differs, or a raise on the collection where every element alone
        returns, falsifies with the collection as witness; a round where
        an element alone raises is not counted. The draws made are
        recorded in `mathema.for_each_draws`, forced and generated
        apart.
    """
    from ._missing_policy import _same_output
    from .authoring import _collection_elements
    from .runtime_types import calling
    target = cj.lhs
    if target not in facts.params:
        return None
    containers = [("list", list), ("tuple", tuple)]
    try:
        import numpy
        containers.append(("array", numpy.asarray))
    except ImportError:
        pass
    try:
        import pandas
        containers.append(("Series", lambda elements: pandas.Series(
            elements, dtype=float)))
    except ImportError:
        pass
    bound = (domain or {}).get(target)
    plan = [("forced", name, make, n) for n in _FOR_EACH_FORCED_LENGTHS
            for name, make in containers]
    plan += [("generated", name, make, n) for n in _FOR_EACH_LENGTHS
             for name, make in containers]
    call = calling(fn, facts)
    counted = {"forced": 0, "generated": 0}
    state = {"idx": 0}

    def trial(args):
        if state["idx"] >= len(plan):
            return None
        how, name, make, n = plan[state["idx"]]
        state["idx"] += 1
        elements = [_synth("float", rng, bound) for _ in range(n)]
        value = make(elements)
        shown = f"{target} = {value!r}"
        alone = []
        for element in elements:
            try:
                alone.append(_call_with_target(call, facts, target, args, element))
            except Exception:
                return None
        counted[how] += 1
        try:
            out = _call_with_target(call, facts, target, args, value)
        except Exception as exc:
            if not elements:
                return (f"{shown} raised {exception_name(exc)}, where for_each "
                        f"gives an empty collection")
            return (f"{shown} raised {exception_name(exc)}, while f returns "
                    f"at each of its elements alone")
        got = None if getattr(out, "ndim", None) == 0 \
            else _collection_elements(out)
        if got is None or len(got) != n:
            what = ("not a collection" if got is None
                    else f"a collection of length {len(got)}")
            return (f"{shown} returned {out!r}, {what}, where for_each gives "
                    f"a collection of length {n}")
        for k, (one, each) in enumerate(zip(got, alone)):
            if not _same_output(one, each):
                return (f"{shown} gives {one!r} at position {k}, while "
                        f"f({target}={elements[k]!r}) alone gives {each!r}")
        return True

    verdict, checked, cx = _probe_trials(fn, facts, target, domain, rng,
                                         len(plan), trial)
    return (verdict, checked, cx, None,
            {"mathema.for_each_draws": dict(counted)})


def _likeness_record(likeness, for_each: bool, classes: tuple = ()) -> dict:
    """Intent:
        What the likeness guard admits for one parameter, as data: the
        likenesses it takes and, for each class of its union, `instance
        of` the class's name, sorted; for a for_each parameter the
        collections whose every element it judges as a number
        (`authoring._FOR_EACH_COLLECTIONS`, `each_of`), sorted; each
        coercion of `authoring._COERCIONS` it takes, as `[given, taken]`
        pairs, sorted; and the missing values it lets through to the
        domain whatever the likeness (`authoring._LIKENESS_EXEMPT`),
        sorted.
    """
    from .authoring import _COERCIONS, _FOR_EACH_COLLECTIONS, _LIKENESS_EXEMPT
    record = {"admits": sorted([*likeness,
                                *(f"instance of {c.__name__}" for c in classes)])}
    if for_each:
        record["each_of"] = sorted(_FOR_EACH_COLLECTIONS)
    record["coercions"] = sorted([given, taken] for given, taken in _COERCIONS
                                 if taken in likeness)
    record["exempt"] = sorted(_LIKENESS_EXEMPT)
    return record


def _enforced_inside(enforced, stated) -> bool:
    """Intent:
        Whether every number the enforced domain admits is in the
        claim's stated domain for the parameter, so that the wrapper
        refuses every number outside the claim's: the claim states none
        (the enforced domain is then the declared one), or both read as
        sets of reals (`_number_set`), the enforced one is a subset, an
        end that one includes and the other leaves out counted as the
        number it is, and neither infinity is admitted by the enforced
        domain and left out by the claim's, each read as the wrapper
        reads a number (`domain.number_member`). A
        named set bound as a string (`"R"`, `"Z"`, `"N"`) is read as
        the claims read it (`domain._as_domain`). Two domains that do
        not read as sets of reals are inside one another only when
        they are the same domain, of the same type. False when they
        cannot be compared.
    """
    if stated is None:
        return True
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .domain import _as_domain, number_member
    try:
        if isinstance(enforced, str):
            enforced = _as_domain(enforced)
        if isinstance(stated, str):
            stated = _as_domain(stated)
        for end in (math.inf, -math.inf):
            if number_member(end, enforced) is not False \
                    and number_member(end, stated) is not True:
                return False
        inner, outer = _number_set(enforced), _number_set(stated)
        if inner is None and outer is None:
            return type(stated) is type(enforced) \
                and not isinstance(stated, tuple) \
                and bool(stated == enforced)
        if inner is None or outer is None:
            return False
        return _with_timeout(lambda: inner.is_subset(outer),
                             FAST_TIMEOUT_SECONDS) is True
    except Exception:
        return False


def _enforced_outside_point(fn, param: str, stated):
    """Intent:
        A number the `enforce_domain` wrapper around `fn` admits for
        `param` that the claim's domain `stated` leaves out, or None
        where the wrapper admits none (`_enforced_inside`), there is no
        such wrapper, or none is found. Each end of either domain is
        tried first as the number it is, then the numbers next to each
        end, so a closed end the claim leaves out is the point found;
        an integer is given as an int. The wrapper's domain only names
        the point to run; the call there decides.
    """
    from .domain import _as_domain, number_member
    enforced = getattr(fn, "__mathema_enforced_domain__", None)
    if not isinstance(enforced, dict) or param not in enforced:
        return None
    inner = enforced[param]
    if _enforced_inside(inner, stated):
        return None
    try:
        inner_dom = _as_domain(inner) if isinstance(inner, str) else inner
        outer_dom = _as_domain(stated) if isinstance(stated, str) else stated
        ends: list = []
        for bound in (outer_dom, inner_dom):
            for piece in getattr(_as_domain(bound), "pieces", ()) or ():
                if isinstance(piece, tuple) and len(piece) == 2:
                    ends += [float(piece[0]), float(piece[1])]
                elif isinstance(piece, frozenset):
                    ends += [float(v) for v in piece
                             if type(v) in (int, float)]
        finite = [e for e in ends if math.isfinite(e)] or [0.0]
        tried = list(dict.fromkeys(
            [*finite, *(e + d for e in finite for d in (-1.0, 1.0, -0.5, 0.5)),
             *(math.nextafter(e, t) for e in finite for t in (-math.inf, math.inf)),
             max(finite) + 1.0, min(finite) - 1.0, 0.5, math.inf, -math.inf]))
        # a number that is not whole first, so a point outside the
        # integers is not a float that equals one
        tried.sort(key=lambda v: math.isfinite(v) and v == int(v))
        for value in tried:
            for shown in ((int(value), value) if math.isfinite(value)
                          and value == int(value) else (value,)):
                if number_member(shown, inner_dom) is True \
                        and number_member(shown, outer_dom) is False:
                    return shown
    except Exception:
        return None
    return None


def _number_set(bound):
    """Intent:
        A domain bound as the sympy set of the numbers it holds: a
        finite set of numbers written as a set (a missing value it
        lists is no number and is left out), else what
        `conjecture._real_set` reads, open ends kept open. None for
        anything else.
    """
    from .conjecture import _real_set
    if isinstance(bound, (set, frozenset)):
        import sympy
        from .domain import exact_number, is_sentinel
        numbers = [v for v in bound if v is not None and not is_sentinel(v)]
        if not all(type(v) in (int, float) and math.isfinite(v)
                   for v in numbers):
            return None
        return sympy.FiniteSet(*[exact_number(v) for v in numbers])
    return _real_set(bound)


def _excluded_probe(fn, facts, cj, domain: dict, rng: random.Random,
                    trials: int):
    """Empirical half of excluded_outside_domain[param]: call fn at
    concrete values provably outside the declared domain (just past
    each boundary, every domain shape supported); every such call
    must raise. A clean return falsifies with the accepted value as
    witness; the exclusion is asserted, not enforced. All raise ->
    holds (the outside is a continuum, so trials never establish).
    When the domain's language declares a `Refusal`, every such call
    must be refused that way instead: any other raise, or a return the
    refusal does not cover, falsifies, and the witness names the
    refusal and what the call did."""
    from .domain import is_missing
    from .probing import _out_of_domain_candidates
    target = cj.lhs
    if target not in facts.params:
        return None
    bounds = domain.get(target)
    if bounds is None:
        return None   # an unstated domain admits everything: no outside
    language_bound = getattr(bounds, "base_type", None) == "L"
    refusals = _declared(bounds, "refusal")
    if language_bound:
        # a language's own near non-members, each named for the language
        # it lies outside, then each value the domain removes with `\`;
        # a language admitting every value of its kind, with nothing
        # removed, has no outside to draw, which is a skip with the reason
        names, candidates = _outside_language(bounds, rng)
        removed = _removed_values(bounds)
        candidates += [v for v in removed
                       if not any(v == seen for seen in candidates)]
        if not candidates:
            return ("skipped", 0,
                    f"L[{names}] has no outside this route can draw: "
                    f"every value of its kind is a member")
    else:
        candidates = [c for c in _out_of_domain_candidates(bounds)
                      if not is_missing(c)]   # missing spellings are
        # is_missing_safe's own hazard, not this member's
        admitted = _enforced_outside_point(fn, target, bounds)
        if admitted is not None:
            # a point the wrapper admits outside the claim's domain is
            # run first: the claim is false wherever the call returns
            candidates = [admitted] + [c for c in candidates
                                       if c != admitted]
    from . import _shapes
    # a space domain (`R^(30,15)`, `[0, 1]^30`) has an outside of its
    # own: a value of another shape, its elements inside the domain
    space_dims = _shapes.dims_of(bounds) if not language_bound else ()
    if not candidates and not space_dims:
        return None
    element_bound = bounds
    if space_dims:
        import dataclasses
        element_bound = dataclasses.replace(bounds, dims=())
    sequence_target = ((facts.param_kinds.get(target) in SEQUENCE_KINDS
                        or bool(space_dims)) and not language_bound)
    # the function receives each value as its own runtime type
    from .runtime_types import calling
    call = calling(fn, facts)
    state = {"idx": 0}
    # every shape just outside the space, each tried in turn: a fixed
    # axis one up and one down, one rank up, one rank down
    outsides = _shapes.outside_shapes(bounds) if space_dims else []
    cycle = len(candidates) + len(outsides)

    def trial(args):
        slot = state["idx"] % cycle
        state["idx"] += 1
        if slot >= len(candidates):
            shape = outsides[slot - len(candidates)]
            value = _shapes.build_shape(
                shape, lambda: _synth("float", rng, element_bound))
            spelled = (f"{target} of shape {_shapes.shape_text(shape)} is "
                       f"outside the declared domain "
                       f"{_shapes.space_text(bounds)}")
        elif language_bound:
            bad = candidates[slot]
            value = bad
            if any(bad == v for v in removed):
                from .domain import render_domain
                where = render_domain(bounds, show_missing=False, ascii_mode=True)
                spelled = (f"{target} = {_witness_value(bad)} "
                           f"(removed from the domain, {where})")
            else:
                spelled = (f"{target} = {_witness_value(bad)} "
                           f"(outside L[{names}]{_why_outside(bad, bounds)})")
        elif sequence_target:
            # a sequence parameter is violated one ELEMENT at a time:
            # a fresh in-domain sequence with one out-of-domain entry,
            # of the shape the space fixes when it fixes one
            bad = candidates[slot]
            if space_dims:
                seq = _shapes.shaped(
                    bounds, rng, lambda: _synth("float", rng, element_bound))
                leaf = seq
                while leaf and isinstance(leaf[0], list):
                    leaf = leaf[0]
                leaf[rng.randrange(len(leaf))] = bad
            else:
                element = (_typed_element_draw(fn, target, None, rng)
                           or (lambda: rng.uniform(-10, 10)))
                seq = [element() for _ in range(4)]
                seq[rng.randrange(len(seq))] = bad
            value = seq
            spelled = f"{target}[...] = {bad!r}"
        else:
            bad = candidates[slot]
            value = bad
            spelled = f"{target} = {bad!r}"
        try:
            out = _call_with_target(call, facts, target, args, value)
        except Exception as exc:
            outcome = ("raised", exc)
        else:
            outcome = ("returned", out)
        if outcome[0] == "raised" and not refusals:
            return True   # rejected, as the claim demands
        if refusals:
            if _matches(refusals, outcome):
                return True
            return (f"{spelled} is outside the declared domain and was not "
                    f"refused the way the language declares "
                    f"({_declared_text(refusals)}): the call "
                    f"{_outcome_text(outcome)}")
        if spelled.endswith(_shapes.space_text(bounds)):
            # the shape round's sentence already says where the value lies
            from .probing import _fmt_value
            return (f"{spelled} but was accepted (returned {_fmt_value(out)}); "
                    f"the exclusion is asserted, not enforced")
        return (f"{spelled} is outside the declared domain but was "
                f"accepted (returned {out!r}); the exclusion is "
                f"asserted, not enforced")

    rounds = max(cycle, min(trials, cycle * 4))
    return _probe_trials(fn, facts, target, domain, rng, rounds, trial)


def _language_pieces(bounds) -> list:
    """Intent:
        `[(name, language)]` for every language piece of a language
        bound, resolved through the registry.
    """
    from .domain import LanguageRef
    from .languages import resolve_language
    return [(piece.text, resolve_language(piece)) for piece in bounds.pieces
            if isinstance(piece, LanguageRef)]


def _language_names(bounds) -> str:
    return " | ".join(name for name, _ in _language_pieces(bounds))


def _declared(bounds, member: str) -> list:
    """Intent:
        The distinct `refusal` or `defined_answer` declarations (as
        `member` names) made by the language pieces of a bound, in
        piece order; empty when the bound is not a language or no piece
        declares one.
    """
    if getattr(bounds, "base_type", None) != "L":
        return []
    out: list = []
    for _, language in _language_pieces(bounds):
        declared = getattr(language, member, None)
        if declared is not None and declared not in out:
            out.append(declared)
    return out


def _outcome_text(outcome) -> str:
    """What a call did, as a witness says it: `raised <name>` or
    `returned <value>`."""
    kind, what = outcome
    if kind == "raised":
        return f"raised {exception_name(what)}"
    from .probing import _fmt_value
    return f"returned {_fmt_value(what)}"


def _matches(declarations: list, outcome) -> bool:
    """Whether a call's `("raised", exc)` or `("returned", value)`
    outcome is one of `declarations`."""
    kind, what = outcome
    if kind == "raised":
        return any(d.matches_raise(what) for d in declarations)
    return any(d.matches_return(what) for d in declarations)


def _declared_text(declarations: list) -> str:
    return " or ".join(d.text for d in declarations)


def _outside_language(bounds, rng: random.Random) -> "tuple[str, list]":
    """Intent:
        `(names, values)`: up to eight distinct near non-members per
        language piece, each checked against the WHOLE bound (a value
        outside one language of a union may lie inside another), and
        the joined language names for the witness. Missing values are
        `is_missing_safe`'s hazard and are left out.
    """
    from .domain import domain_contains, is_missing
    pieces = _language_pieces(bounds)
    out: list = []
    for _, language in pieces:
        for _ in range(8):
            value = language.outside(rng)
            if value is None or is_missing(value):
                continue
            if domain_contains(value, bounds):
                continue
            if not any(value == seen for seen in out):
                out.append(value)
    return " | ".join(name for name, _ in pieces), out


def _removed_values(bounds) -> list:
    """Intent:
        The values a domain removes with `\\` (`""` for
        `L[unicode] \\ {""}`), each lying outside it, in a fixed order;
        missing values are `is_missing_safe`'s hazard and are left out.
    """
    from .domain import domain_contains, is_missing
    return sorted((v for v in getattr(bounds, "excluded", ()) or ()
                   if not is_missing(v) and not domain_contains(v, bounds)),
                  key=repr)


def _witness_value(value) -> str:
    """A witness value as a counterexample shows it: a string by its
    repr, anything else as the probe formats it, so a record with only a
    default repr shows its fields."""
    if isinstance(value, str):
        return repr(value)
    from .probing import _fmt_value
    return _fmt_value(value)


def _witness_coordinate(value) -> str:
    """A witness coordinate at full precision (`probing._fmt_coordinate`),
    a string by its repr, so the point reads back as the one checked."""
    if isinstance(value, str):
        return repr(value)
    return _fmt_coordinate(value)


def _why_outside(value, bounds) -> str:
    """Intent:
        Why `value` is not a member, as the witness states it: the first
        problem the bound's first language explains, ` at <path>: <why>`,
        or `: <why>` for the value as a whole; empty when no language
        explains it.
    """
    for _, language in _language_pieces(bounds):
        try:
            problems = language.explain(value) or []
        except Exception:
            continue
        if problems:
            first = problems[0]
            where = f" at {first.path}" if first.path else ""
            return f"{where}: {first.predicate}"
    return ""


def _language_corpus(bounds, rng: random.Random) -> "tuple[str, list]":
    """Intent:
        The fuzz corpus for a parameter bound to a language:
        `(label, [(value, side)])` with the language's own hazards and
        four draws, each on the side of the claim's domain it falls (a
        value the claim excludes is outside), then its near non-members
        outside, so a crash is reported for the side it happened on;
        `label` names the domain as the claim writes it.
    """
    from .domain import domain_contains, is_missing, render_domain
    names, outsides = _outside_language(bounds, rng)
    drawn: list = []
    for _, language in _language_pieces(bounds):
        drawn.extend(h.value for h in language.hazards())
        drawn.extend(language.sample(rng) for _ in range(4))
    if any(not is_missing(v) for v in getattr(bounds, "excluded", ()) or ()):
        # a value the claim excludes is outside its domain, and the label
        # is the domain as written, exclusion included
        label = render_domain(bounds, show_missing=False, ascii_mode=True)
    else:
        label = f"L[{names}]"
    sides = [(v, "inside" if domain_contains(v, bounds) else "outside") for v in drawn]
    return label, sides + [(v, "outside") for v in outsides]


def _shrink_in_language(value, still_fails, bounds):
    """Intent:
        A smaller witness that `still_fails`, tried first through each
        language's own `shrink` candidates (which stay members) and
        then through the generic deletion shrinker; `still_fails`
        carries the side condition, so the witness never crosses the
        language boundary.
    """
    from ._shrink import shrink
    best = value
    changed = True
    while changed:
        changed = False
        for _, language in _language_pieces(bounds):
            for candidate in language.shrink(best):
                if len(str(candidate)) < len(str(best)) and still_fails(candidate):
                    best, changed = candidate, True
                    break
            if changed:
                break
    return shrink(best, still_fails)


def _is_deterministic_derive(fn, facts, lhs_src: str, rhs_src: str,
                             relation: str, domain: dict | None = None,
                             tolerance: float | None = None):
    """Intent:
        is_deterministic by examination (`_examine.examine`): falsified
        at the first hidden input (the environment, the clock, a file, a
        module-level value the call changes, a draw from a shared
        generator), undecided with the reasons when something cannot be
        read or a threaded reduction is reached, proven when the result
        depends on the arguments alone.
    """
    from ._examine import examine
    effects = examine(fn)
    return _examined_verdict(effects.hidden_reads,
                             [*effects.unknowns, *effects.order_sensitive],
                             "reads nothing its arguments do not carry",
                             effects, domain)




def _is_reproducible_derive(fn, facts, lhs_src: str, rhs_src: str,
                            relation: str, domain: dict | None = None,
                            tolerance: float | None = None):
    """Intent:
        is_reproducible by examination: as is_deterministic, with every
        draw allowed only from the generator or seed the function takes
        (`seed_parameter`), so all its randomness comes through that
        parameter.
    """
    from ._examine import examine
    generator = _generator_parameter(fn, facts)
    effects = examine(fn, generator)
    return _examined_verdict(effects.hidden_reads,
                             [*effects.unknowns, *effects.order_sensitive],
                             "draws only from the generator it is passed "
                             "and reads nothing else its arguments do not "
                             "carry" if generator else
                             "reads nothing its arguments do not carry, "
                             "no random generator included",
                             effects, domain)


#: parameter names read as a seed or a random generator
_SEED_NAMES = frozenset({"seed", "rng", "random_state", "key"})


def _seed_annotation_kind(annotation) -> "str | None":
    """Intent:
        Which generator type a parameter annotation names:
        `"generator"` (numpy's `Generator`), `"random_state"` (numpy's
        `RandomState`), `"random"` (`random.Random`), or None. A string
        annotation is read by its last dotted name.
    """
    if annotation is None:
        return None
    text = annotation if isinstance(annotation, str) else (
        f"{getattr(annotation, '__module__', '')}."
        f"{getattr(annotation, '__qualname__', repr(annotation))}")
    last = text.strip("'\" ").rsplit(".", 1)[-1]
    if last == "Generator" and ("numpy" in text or "np." in text
                                or text.strip("'\" ") == "Generator"):
        return "generator"
    if last == "RandomState":
        return "random_state"
    if last == "Random" and ("random" in text.lower()):
        return "random"
    return None


def _generator_parameter(fn, facts) -> "str | None":
    """Intent:
        The parameter that passes in a random generator (a numpy
        `Generator` or `RandomState`, or a `random.Random`, by annotation,
        or a parameter named `rng` or `random_state`), or None. Drawing
        from it moves the caller's own generator, which is not a state
        change for is_state_safe.
    """
    import inspect
    param = seed_parameter(fn, facts)
    if param is None:
        return None
    try:
        annotation = callable_signature(fn).parameters[param].annotation
    except (TypeError, ValueError, KeyError):
        annotation = inspect.Parameter.empty
    if annotation is not inspect.Parameter.empty \
            and _seed_annotation_kind(annotation) is not None:
        return param
    return param if param in ("rng", "random_state") else None


def seed_parameter(fn, facts) -> "str | None":
    """Intent:
        The parameter that seeds `fn`'s randomness: one named `seed`,
        `rng`, `random_state` or `key`, or one annotated as a numpy
        `Generator` or `RandomState` or a `random.Random`; the first
        such parameter, or None when the function takes none.
    """
    import inspect
    try:
        signature = callable_signature(fn)
    except (TypeError, ValueError):
        signature = None
    for p in facts.params:
        if p in _SEED_NAMES:
            return p
        if signature is not None and p in signature.parameters:
            annotation = signature.parameters[p].annotation
            if annotation is not inspect.Parameter.empty \
                    and _seed_annotation_kind(annotation) is not None:
                return p
    return None




def _is_empty_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                          relation: str, domain: dict | None = None,
                          tolerance: float | None = None):
    """Intent:
        The structural half of is_empty_safe[xs]: proven when the
        container parameter carries an explicit raising emptiness guard
        (`if not xs: raise`, `if len(xs) == 0: raise`) and f, called
        with the empty container, does raise there: the empty boundary
        is deliberately rejected. Undecided (None) otherwise: the probe
        decides what f does at the empty input.

    Notes:
        rhs_src/relation/tolerance kept for protocol uniformity;
        `lhs_src` is the parameter itself.
    """
    from .hazards import _emptiness_guard_line, _emptiness_guard_params
    from .symbolic import ProofResult
    param = lhs_src
    if facts.param_kinds.get(param) not in (*SEQUENCE_KINDS, "table"):
        return None
    if param not in _emptiness_guard_params(facts):
        return None
    value, shown = _empty_value(fn, facts, param, None)
    args = _synth_other_params(fn, facts, param, domain or {}, random.Random(0))
    try:
        with _pinned_float_env():
            _call_with_target(fn, facts, param, args, value)
    except Exception as exc:
        line = _emptiness_guard_line(facts, param)
        return ProofResult(
            "proven",
            sketch=f"{shown}: f raised {exception_name(exc)} behind the guard"
                   + (f" on line {line}" if line else ""),
            meta={"mathema.witness_executed": True})
    return None


def _uses_as_matrix(facts, target: str) -> bool:
    """Whether the body reads a parameter as a matrix: a matrix marker,
    or the parameter handed to a `linalg` function, `trace`, `@`, or
    `.T`."""
    import ast
    if facts.param_kinds.get(target) == "mat":
        return True
    tree = getattr(facts, "tree", None)
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and any(
                isinstance(a, ast.Name) and a.id == target for a in node.args):
            func = node.func
            dotted = ast.unparse(func)
            if ".linalg." in f".{dotted}" or dotted.endswith(("trace", "linalg.det")):
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult) and any(
                isinstance(side, ast.Name) and side.id == target
                for side in (node.left, node.right)):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "T" \
                and isinstance(node.value, ast.Name) and node.value.id == target:
            return True
    return False


def _empty_value(fn, facts, target: str, cj=None) -> tuple:
    """Intent:
        `(value, shown)`: the empty container for `target`, realised
        through its runtime type, and how the record says what was
        built: `xs = [] (an empty float Series)`, `A = [] (an empty 0 by
        0 numpy.ndarray)`, `df = {r: []} (a frame with zero rows)`. An
        empty matrix has zero rows by the column count a claim's binding
        fixes, else 0 by 0.
    """
    from .runtime_types import realised_parameters
    adapter = getattr(realised_parameters(facts).get(target), "adapter", None) or ""
    kind = facts.param_kinds.get(target)
    if kind == "table" or adapter in ("pandas.DataFrame", "polars.DataFrame"):
        from .conjecture import _table_columns
        columns = _table_columns(target, cj, facts) if cj is not None else ["a"]
        shown = f"{target} = {{{', '.join(f'{c}: []' for c in columns)}}} (a frame with zero rows)"
        if adapter == "polars.DataFrame":
            import polars as pl
            return pl.DataFrame({c: pl.Series([], dtype=pl.Float64)
                                 for c in columns}), shown
        import pandas as pd
        return pd.DataFrame({c: pd.Series([], dtype=float) for c in columns}), shown
    if _uses_as_matrix(facts, target):
        import numpy as np
        from ._floor import fixed_sizes
        bound = (getattr(cj, "domain", None) or {}).get(target) if cj is not None else None
        fixed = fixed_sizes(bound)
        cols = fixed[1] if len(fixed) > 1 and fixed[1] is not None else 0
        value = np.zeros((0, cols))
        if adapter not in ("numpy.ndarray", ""):
            value = value.tolist()
        runtime = "numpy.ndarray" if adapter in ("numpy.ndarray", "") else "matrix"
        return value, f"{target} = [] (an empty 0 by {cols} {runtime})"
    if adapter == "numpy.ndarray":
        import numpy as np
        return np.array([], dtype=float), f"{target} = [] (an empty numpy.ndarray)"
    if adapter == "pandas.Series":
        import pandas as pd
        return pd.Series([], dtype=float), f"{target} = [] (an empty float Series)"
    if adapter == "polars.Series":
        import polars as pl
        return (pl.Series([], dtype=pl.Float64),
                f"{target} = [] (an empty Float64 polars Series)")
    return [], f"{target} = [] (an empty list)"


def _empty_values(fn, facts, target: str, cj=None) -> list:
    """Intent:
        Every `(value, shown)` empty input `target` admits: the empty
        container `_empty_value` builds, and, where that is the empty
        list, the empty value of every other type the annotation
        admits. A parameter that takes a plain sequence of any kind (no
        annotation, a tuple, an abstract `Sequence`, `Collection`,
        `Iterable`, `Any`) admits the empty tuple; a member of a union
        or an optional's inner type that is `str`, `bytes`,
        `bytearray`, `dict`, `set`, `frozenset` or `range` admits that
        type's empty value.
    """
    import collections.abc as _abc
    import re
    import types
    import typing
    first = _empty_value(fn, facts, target, cj)
    if not isinstance(first[0], list) or first[0] != [] \
            or not first[1].endswith("(an empty list)"):
        return [first]
    try:
        annotation = typing.get_type_hints(fn).get(
            target, inspect.signature(fn).parameters[target].annotation)
    except Exception:
        try:
            annotation = inspect.signature(fn).parameters[target].annotation
        except (KeyError, TypeError, ValueError):
            return [first]
    # :draft the words each empty value is shown by
    others = {tuple: ((), "() (an empty tuple)"),
              str: ("", "'' (an empty str)"),
              bytes: (b"", "b'' (an empty bytes)"),
              bytearray: (bytearray(), "bytearray() (an empty bytearray)"),
              dict: ({}, "{} (an empty dict)"),
              set: (set(), "set() (an empty set)"),
              frozenset: (frozenset(), "frozenset() (an empty frozenset)"),
              range: (range(0), "range(0, 0) (an empty range)")}
    by_word = {"tuple": tuple, "Tuple": tuple, "str": str, "bytes": bytes,
               "bytearray": bytearray, "dict": dict, "Dict": dict,
               "set": set, "Set": set, "frozenset": frozenset,
               "FrozenSet": frozenset, "range": range}
    admitted: list = []

    def admit(kind) -> None:
        if kind not in admitted:
            admitted.append(kind)

    def read(note, member: bool) -> None:
        """Note the types `note` admits; `member` when it is a member
        of a union or optional."""
        if isinstance(note, str):
            # an annotation left as text: read by the words it names
            if re.search(r"\b(Sequence|Collection|Iterable|Reversible|"
                         r"Container|Sized|Any|object)\b", note):
                admit(tuple)
            joined = bool(re.search(r"\||\b(Union|Optional)\b", note))
            for word, kind in by_word.items():
                if re.search(rf"\b{word}\b", note) \
                        and (kind is tuple or joined):
                    admit(kind)
            return
        origin = typing.get_origin(note) or note
        if origin is typing.Union or isinstance(note, types.UnionType):
            for inner in typing.get_args(note):
                read(inner, True)
            return
        if origin is typing.Annotated:
            read(typing.get_args(note)[0], member)
            return
        if (note is inspect.Parameter.empty or origin is tuple
                or origin in (typing.Any, object)
                or origin in (_abc.Sequence, _abc.Collection,
                              _abc.Iterable, _abc.Reversible,
                              _abc.Container, _abc.Sized)):
            admit(tuple)
        elif member and origin in others:
            admit(origin)

    read(annotation, False)
    return [first, *((others[kind][0], f"{target} = {others[kind][1]}")
                     for kind in others if kind in admitted)]


def _realised(fn, facts, target: str, cells: list, cj=None):
    """A container of `cells` for `target`, through its runtime type: a
    float numpy array, a float pandas or polars Series (an int one when
    every cell is an int), a frame whose columns (the ones the body
    reads) hold `cells` each, a plain list for a list parameter; the
    empty container through `_empty_value`."""
    if not cells:
        return _empty_value(fn, facts, target, cj)[0]
    from .runtime_types import realised_parameters
    adapter = getattr(realised_parameters(facts).get(target), "adapter", None) or ""
    kind = facts.param_kinds.get(target)
    if kind == "table" or adapter in ("pandas.DataFrame", "polars.DataFrame"):
        from .conjecture import _table_columns
        columns = _table_columns(target, cj, facts) if cj is not None else ["a", "b"]
        if adapter == "polars.DataFrame":
            import polars as pl
            return pl.DataFrame({c: pl.Series(cells, dtype=pl.Float64) for c in columns})
        import pandas as pd
        return pd.DataFrame({c: pd.Series(cells, dtype=float) for c in columns})
    if _uses_as_matrix(facts, target):
        import numpy as np
        side = int(math.isqrt(len(cells))) or 1
        grid = np.array(cells[: side * side], dtype=float).reshape(side, side)
        return grid if adapter in ("numpy.ndarray", "") else grid.tolist()
    ints = all(isinstance(c, int) and not isinstance(c, bool) for c in cells)
    if adapter == "numpy.ndarray":
        import numpy as np
        return np.array(cells) if ints else np.array(cells, dtype=float)
    if adapter == "pandas.Series":
        import pandas as pd
        return pd.Series(cells) if ints else pd.Series(cells, dtype=float)
    if adapter == "polars.Series":
        import polars as pl
        return pl.Series(cells) if ints else pl.Series(cells, dtype=pl.Float64)
    return list(cells)


def _empty_outcome(out, declared: "str | None") -> "str | None":
    """Why a value returned for the empty input fails, or None: a hole,
    an undeclared None, an infinity."""
    from ._missing_words import value_shown
    from .domain import member_of
    if out is None:
        if declared:
            return None
        return ("f returned None for the empty input; declare the return type "
                "Optional[float], raise, or return a value")
    try:
        word = member_of(out)
    except Exception:
        word = None
    if word not in (None, "None"):
        return f"f returned {word} for the empty input; raise, or return a value"
    try:
        as_float = float(out)
    except (TypeError, ValueError):
        # a container: each slot is read as a returned value is
        from ._missing_policy import no_value_slots
        from .probing import holds_inf
        if no_value_slots(out).count() or holds_inf(out):
            return (f"f returned {value_shown(out)} for the empty input; raise, or "
                    f"return a value")
        return None
    if math.isinf(as_float):
        return (f"f returned {value_shown(as_float)} for the empty input; raise, or "
                f"return a value")
    return None


def _empty_probe(fn, facts, cj, domain: dict, rng: random.Random,
                 trials: int):
    """Empirical half of is_empty_safe[xs]: call fn with every empty
    input the parameter admits (`_empty_values`: the empty container
    realised through its runtime type, and the empty tuple beside the
    empty list for a plain sequence), then a single-element and a
    longer one (every other parameter freshly sampled). At an empty
    input a raise behind a recognized emptiness guard passes, an
    unguarded raise fails, a finite value passes, a hole fails, and a
    None fails unless the return type declares it. What f does on a
    non-empty input says nothing about the empty one and never fails
    the claim. The row says what f did at the empty input."""
    from ._missing_words import declared_optional_return, value_shown
    from .hazards import _emptiness_guard_params
    target = cj.lhs
    if facts.param_kinds.get(target) not in (*SEQUENCE_KINDS, "table"):
        return None
    guarded = target in _emptiness_guard_params(facts)
    declared = declared_optional_return(fn)
    empties = _empty_values(fn, facts, target, cj)
    shapes = ("empty", "single", "longer") + tuple(
        f"empty:{i}" for i in range(1, len(empties)))
    state: dict = {"idx": 0, "said": None}

    element = (_typed_element_draw(fn, target, None, rng)
               or (lambda: rng.uniform(-10, 10)))

    def trial(args):
        shape = shapes[state["idx"] % len(shapes)]
        state["idx"] += 1
        empty_at = (0 if shape == "empty" else int(shape.split(":")[1])
                    if shape.startswith("empty:") else None)
        cells = ([] if empty_at is not None
                 else [element()] if shape == "single"
                 else [element() for _ in range(5)])
        if empty_at is not None:
            value, shown = empties[empty_at]
        else:
            value = _realised(fn, facts, target, cells, cj)
        try:
            with _pinned_float_env():
                out = _call_with_target(fn, facts, target, args, value)
        except Exception as exc:
            name = type(exc).__name__
            if empty_at is not None:
                if guarded:
                    state["said"] = state["said"] or f"{shown}: f raised {name} behind a guard"
                    return True   # deliberate rejection
                return (f"{shown}: f raised {name} with no guard for the empty input; "
                        f"guard it (`if not {target}: raise ValueError(...)`) so the "
                        f"raise is deliberate, or return a value")
            # a non-empty input is no case of the empty one
            return True
        if empty_at is not None:
            why = _empty_outcome(out, declared)
            if why is not None:
                return f"{shown}: {why}"
            state["said"] = state["said"] or (
                f"{shown}: f returned None, as its return type {declared} declares"
                if out is None else f"{shown}: f returned {value_shown(out)}")
            return True
        return True

    result = _probe_trials(fn, facts, target, domain, rng,
                           max(trials // 4, 9), trial)
    verdict, checked, cx = result
    if verdict == "holds" and len(facts.params) == 1:
        # the empty container is one input, and with no other parameter
        # to vary, calling f with it is the whole case
        return ("proven", checked, None, state["said"])
    if verdict == "holds" and state["said"]:
        return ("holds", checked, None, state["said"])
    return result


#: exception types that mean the function stumbled on an input it did not
#: handle, an accidental crash, as opposed to a deliberate rejection
#: (a ValueError from a validating guard, which is not in this set).
_ACCIDENTAL_CRASHES = (TypeError, IndexError, UnicodeError, RecursionError,
                       AttributeError, KeyError, OverflowError)


def _is_language_defined_derive(fn, facts, lhs_src: str, rhs_src: str,
                                    relation: str, domain: dict | None = None,
                                    tolerance: float | None = None):
    """Intent:
        Structural half of is_language_defined: decline. "No
        accidental crash on ANY string" is not something the derive
        route can establish symbolically over arbitrary code, so the
        member is empirical, this returns None and the fuzz + shrink
        probe does the work.
    """
    return None


def _plain_str_parameter(fn, target: str) -> bool:
    """Intent:
        Whether `fn`'s parameter `target` is annotated plain `str`, or
        `str` with None admitted (`Optional[str]`, `str | None`,
        `Union[str, None]`), as a type or as its text: the annotation
        mathema reads as every string, rather than a language marker or
        an adaptor's type.
    """
    try:
        annotation = inspect.signature(fn).parameters[target].annotation
    except (KeyError, TypeError, ValueError):
        return False
    if isinstance(annotation, str):
        import typing
        names = {**getattr(fn, "__globals__", {}), "typing": typing,
                 "Optional": typing.Optional, "Union": typing.Union}
        try:
            annotation = eval(annotation, names)
        except Exception:
            return annotation.replace(" ", "") in (
                "str", "str|None", "None|str", "Optional[str]",
                "typing.Optional[str]", "Union[str,None]", "Union[None,str]",
                "typing.Union[str,None]", "typing.Union[None,str]")
    return _str_or_none(annotation)


def _str_or_none(annotation) -> bool:
    """Whether `annotation` is `str`, or a union of `str` with None."""
    import types
    import typing
    if annotation is str:
        return True
    union_types = (typing.Union, getattr(types, "UnionType", typing.Union))
    if typing.get_origin(annotation) in union_types:
        return set(typing.get_args(annotation)) == {str, type(None)}
    return False


#: the refused strings a record of an unbound is_language_defined names
_REFUSALS_SHOWN = 6


def _rerun(minimal, run, value, outcome):
    """Intent:
        A shrunk witness and what it did: `minimal` with what `run`
        reports for it when run again, or, when that run shows no
        failure, the unshrunk `value` with its own `outcome`.
    """
    again = run(minimal)
    return (minimal, again) if again is not None else (value, outcome)


def _arbitrary_input_probe(fn, facts, cj, domain: dict, rng: random.Random,
                           trials: int):
    """Empirical half of is_language_defined[s]: feed the target
    string parameter every edge case in the corpus (empty, whitespace,
    control chars, combining/zero-width marks, non-ascii, a very long
    string, injection-/format-/path-shaped strings) plus a few random
    draws, every other parameter freshly sampled.

    With a language bound, the language is the declared domain: a
    member must get an answer, a return or an exit status (the
    statuses a declared `DefinedAnswer` names, when it names them), so
    any other raise on a member falsifies, guarded or not and of any
    type; a non-member must get the declared `Refusal`, else any raise
    (an exit included), so a value returned for it falsifies. The
    witness is shrunk inside (or outside) the language.

    With no language bound, the function's refusals define its
    language: an exit, a raise the function GUARDS (a validating
    `if ...: raise`/`assert`) and a deliberate exception type (a
    ValueError) refuse the string, and the record's note states the
    strings refused and how. Only an ACCIDENTAL-type exception
    (TypeError/IndexError/UnicodeError/RecursionError/AttributeError/
    KeyError/OverflowError) raised with NO validating guard is a crash:
    the minimal triggering string is found by shrinking and returned as
    the witness.

    Whether or not a check is running, a shrunk witness fails the way
    the string it came from did (the same exception), and its text
    names what the shrunk string's own call did, run again; when that
    run does not fail, the unshrunk string is the witness (`_rerun`)."""
    from ._sampling import _STRING_SPECIALS, _synth_string
    from ._shrink import shrink
    from .analysis import _guards
    from .domain import domain_contains

    target = cj.lhs
    bound = domain.get(target)
    # a language the claim binds, or one the parameter's annotation
    # names, is the declared domain; the strings mathema reads a plain
    # `str` annotation as (every string) are no declaration, and leave
    # the function's refusals to define its language
    language_bound = (getattr(bound, "base_type", None) == "L"
                      and (target in (cj.domain or {})
                           or not _plain_str_parameter(fn, target)))
    if facts.param_kinds.get(target) != "string" and not language_bound:
        return None
    if not language_bound and getattr(bound, "base_type", None) == "L":
        bound = None
    # with no body there is no guard to read: an accidental-type raise
    # is then neither a declared rejection nor a crash, and the run is
    # unknown with the reason
    unread = facts.tree is None
    guarded = (not unread
               and _guards(facts.tree, facts.params).get(target) in ("raise", "assert"))
    unreadable: dict = {}

    # the last call's refusal (an exit, a guarded raise or a deliberate
    # one), by name, for the record of the boundary the function draws
    last: dict = {}

    def crash_on(args, value):
        last.pop("refused", None)
        try:
            with _pinned_float_env():
                _call_with_target(fn, facts, target, args, value)
        except _ACCIDENTAL_CRASHES as exc:
            if guarded:
                last["refused"] = exception_name(exc)
                return None
            return type(exc).__name__
        except Exception as exc:
            # a deliberate/other exception, an exit included, refuses
            last["refused"] = exception_name(exc)
            return None
        return None

    answers = _declared(bound, "defined_answer") if language_bound else []
    if answers:
        from ._exits import exiting_as_raise
        answering = exiting_as_raise(fn)

    def unanswered(args, value):
        """None when the call gets an answer the language declares,
        else what the call did."""
        try:
            with _pinned_float_env():
                out = _call_with_target(answering, facts, target, args, value)
        except Exception as exc:
            outcome = ("raised", exc)
        else:
            outcome = ("returned", out)
        return None if _matches(answers, outcome) else _outcome_text(outcome)

    from .conjecture import _text_set_members
    members = _text_set_members(bound)
    sampled = None
    if language_bound:
        # the declared language's own hazards and members, then its
        # near non-members: a crash is reported for the side it happened
        # on, and the witness shrinks without crossing the boundary
        names, corpus = _language_corpus(bound, rng)
    elif members is not None:
        # a finite set of strings: every member works, and nothing
        # outside the set is the parameter's
        names = ""
        corpus = [(v, None) for v in members]
        sampled = (f"every member of {target} tried "
                   f"({len(members)} member{'s' if len(members) != 1 else ''})")
    else:
        names = ""
        corpus = [(v, None) for v in
                  list(_STRING_SPECIALS) + [_synth_string(rng) for _ in range(8)]]
    state = {"i": 0}

    from ._exits import exiting_as_raise
    called = exiting_as_raise(fn)
    refusals = _declared(bound, "refusal") if language_bound else []

    def outcome_of(args, value):
        """What the call does: `("raised", exc)`, an exit included, or
        `("returned", value)`."""
        try:
            with _pinned_float_env():
                out = _call_with_target(called, facts, target, args, value)
        except Exception as exc:
            return ("raised", exc)
        return ("returned", out)

    def failed_in_language(args, value, side):
        """None when the call does what the language asks of a member
        (an answer: a return or an exit status) or a non-member (the
        declared refusal, else any raise), else what it did."""
        outcome = outcome_of(args, value)
        kind, what = outcome
        if side == "inside":
            if kind == "returned" or isinstance(what, SystemExit):
                return None
            return _outcome_text(outcome)
        if refusals:
            return None if _matches(refusals, outcome) else _outcome_text(outcome)
        return None if kind == "raised" else _outcome_text(outcome)

    def trial(args):
        if state["i"] >= len(corpus):
            return True
        value, side = corpus[state["i"]]
        state["i"] += 1
        if language_bound and not (answers and side == "inside"):
            # the language is the declared domain: a member must get an
            # answer, a non-member a refusal
            did = failed_in_language(args, value, side)
            if did is None:
                return True
            inside_now = side == "inside"
            minimal = _shrink_in_language(
                value, lambda s: (failed_in_language(args, s, side) is not None
                                  and bool(domain_contains(s, bound)) == inside_now),
                bound)
            minimal, did = _rerun(minimal, lambda s: failed_in_language(args, s, side),
                                  value, did)
            if inside_now:
                return (f"{target} = {_witness_value(minimal)} (inside {names}) "
                        f"{did}, where a member of the language its domain "
                        f"declares gets an answer (a return or an exit "
                        f"status)")
            expected = (_declared_text(refusals) if refusals
                        else "a raise or an exit")
            return (f"{target} = {_witness_value(minimal)} (outside {names}) "
                    f"{did}, where a non-member is refused ({expected})")
        if answers and side == "inside":
            did = unanswered(args, value)
            if did is None:
                return True
            minimal = _shrink_in_language(
                value, lambda s: (unanswered(args, s) is not None
                                  and bool(domain_contains(s, bound))), bound)
            minimal, did = _rerun(minimal, lambda s: unanswered(args, s), value, did)
            return (f"{target} = {_witness_value(minimal)} (inside {names}) "
                    f"{did}, not the defined answer the "
                    f"language declares ({_declared_text(answers)})")
        exc = crash_on(args, value)
        if exc is None:
            if "refused" in last and len(refused) < _REFUSALS_SHOWN \
                    and all(v != value for v, _ in refused):
                refused.append((value, last["refused"]))
            elif "refused" in last:
                refused_more[0] += 1
            return True
        if unread:
            if "said" in unreadable:
                return None
            if side is not None:
                inside_now = side == "inside"
                minimal = _shrink_in_language(
                    value, lambda s: (crash_on(args, s) == exc
                                      and bool(domain_contains(s, bound)) == inside_now),
                    bound)
                value, exc = _rerun(minimal, lambda s: crash_on(args, s), value, exc)
                shown = f"{_witness_value(value)} ({side} {names})"
            elif members is None:
                minimal = shrink(value, lambda s: crash_on(args, s) == exc)
                value, exc = _rerun(minimal, lambda s: crash_on(args, s), value, exc)
                shown = repr(value)
            else:
                shown = repr(value)
            unreadable["said"] = (
                f"{target} = {shown} raised {exc}, and {facts.name} has no "
                f"Python source to read whether a validating guard raises "
                f"it or it is an unguarded crash")
            return None
        if side is None and members is not None:
            return (f"{target} = {value!r}, a member of its set, raised {exc}, "
                    f"an unguarded crash, not a declared rejection")
        if side is None:
            minimal = shrink(value, lambda s: crash_on(args, s) == exc)
            minimal, exc = _rerun(minimal, lambda s: crash_on(args, s), value, exc)
            return (f"{target} = {minimal!r} raised {exc} on arbitrary input, "
                    f"an unguarded crash, not a declared rejection")
        inside = side == "inside"

        def still_fails(s):
            return (crash_on(args, s) == exc
                    and bool(domain_contains(s, bound)) == inside)

        minimal = _shrink_in_language(value, still_fails, bound)
        minimal, exc = _rerun(minimal, lambda s: crash_on(args, s), value, exc)
        return (f"{target} = {_witness_value(minimal)} ({side} {names}) raised {exc} on "
                f"arbitrary input, an unguarded crash, not a declared "
                f"rejection")

    refused: list = []
    refused_more = [0]
    verdict, checked, cx = _probe_trials(fn, facts, target, domain, rng,
                                         max(trials, len(corpus)), trial)
    if unreadable and verdict != "falsified":
        return ("unknown", checked, unreadable["said"])
    meta: dict = {}
    if sampled is not None:
        meta["mathema.sampled"] = sampled
    if refused and not language_bound:
        # with no language bound, the function's refusals draw the
        # boundary of its language: the record states it
        shown = ", ".join(f"{_witness_value(v)} ({name})" for v, name in refused)
        more = (f" and {refused_more[0]} more" if refused_more[0] else "")
        meta["mathema.caveat"] = (f"the function's refusals define its "
                                  f"language here; refused: {shown}{more}")
    if meta:
        return verdict, checked, cx, meta
    return verdict, checked, cx


def _type_guard_raise_lines(fn, facts, param: str) -> frozenset:
    """Intent:
        The file lines of the `raise` statements a type guard on
        `param` makes: those standing directly in a branch, the body or
        the `else`, of an `if` whose test reads `param`'s type
        (`isinstance(param, ...)` or `type(param)`). A raise nested
        under a further test (a value check) is not the guard's. Empty
        when `fn` has no code object or no source tree.
    """
    import ast as _ast

    from ._math_vocab import _call_name
    code = getattr(_families._owner(fn), "__code__", None)
    if code is None or facts.tree is None:
        return frozenset()

    def reads_type(test) -> bool:
        return any(isinstance(n, _ast.Call)
                   and _call_name(n) in ("isinstance", "type")
                   and bool(n.args) and isinstance(n.args[0], _ast.Name)
                   and n.args[0].id == param
                   for n in _ast.walk(test))
    lines = set()
    for node in _ast.walk(facts.tree):
        if isinstance(node, _ast.If) and reads_type(node.test):
            for stmt in (*node.body, *node.orelse):
                if isinstance(stmt, _ast.Raise):
                    lines.add(code.co_firstlineno + stmt.lineno - 1)
    return frozenset(lines)


def _raised_at(exc: BaseException, fn) -> "int | None":
    """Intent:
        The file line of `fn`'s own frame that `exc` was raised from,
        when the innermost frame of its traceback is `fn`'s; else None.
    """
    code = getattr(_families._owner(fn), "__code__", None)
    tb = exc.__traceback__
    if tb is None or code is None:
        return None
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_lineno if tb.tb_frame.f_code is code else None


def _is_representation_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                                   relation: str, domain: dict | None = None,
                                   tolerance: float | None = None):
    """Intent:
        The structural half of is_representation_safe[param]: does the
        body's own type discipline provably match the declared
        domain's representation policy? Proven when the policy admits
        exactly one machine spelling (an integer-typed bound) AND
        raising type guards enforce it completely (accepting int and
        rejecting bool; isinstance(x, int) alone lets True through,
        so the bool rejection must be explicit). Disproven, with a
        corroborating real call as witness, when a recognized guard
        raises on a spelling the policy admits: a call's raise counts
        only when it comes from a `raise` of that guard, whose line the
        witness names, whether or not a check is running. Everything
        else is
        undecided (None): the cross-spelling probe settles it.

    Notes:
        This deliberately is NOT what mypy checks. mypy proves static
        name-level type consistency without running anything;
        this claim is about VALUE-level representation policy (the
        domain's own machine-int-only reading of Z) and behavioural
        agreement at the same mathematical point, annotations here
        are structural evidence, never trusted facts. rhs_src/
        relation/tolerance kept for protocol uniformity; `lhs_src` is
        param itself.
    """
    from .domain import _as_domain
    from .hazards import _spelling_values, _type_guard_params
    from .symbolic import ProofResult
    param = lhs_src
    if param not in facts.params:
        return None
    from .hazards import numeric_or_enum
    if not numeric_or_enum(fn, facts, param):
        return None
    domain = domain or {}
    bounds = domain.get(param)
    try:
        base_type = _as_domain(bounds).base_type
    except Exception:
        return None
    guard = _type_guard_params(facts).get(param)
    integer_only = base_type in ("Z", "N")
    if integer_only and guard is not None \
            and guard["accepts"] == frozenset({"int"}) \
            and "bool" in guard["rejects"]:
        return ProofResult(
            "proven",
            sketch=f"{param}'s integer-typed domain admits exactly one "
                   f"machine spelling, and the body's raising type "
                   f"guards enforce it (int accepted, bool explicitly "
                   f"rejected)")
    if guard is not None:
        admitted_spellings = ({"int"} if integer_only
                              else {"int", "float"})
        rejected_admitted = sorted(guard["rejects"] & admitted_spellings)
        if rejected_admitted:
            spelling = rejected_admitted[0]
            values = _spelling_values(bounds) or [1]
            caster = int if spelling == "int" else float
            corroborating_rng = random.Random(0)
            guard_lines = _type_guard_raise_lines(fn, facts, param)
            for v in values:
                args = _synth_other_params(fn, facts, param, domain,
                                           corroborating_rng)
                try:
                    _call_with_target(fn, facts, param, args, caster(v))
                except Exception as exc:
                    line = _raised_at(exc, fn)
                    if line not in guard_lines:
                        continue
                    return ProofResult(
                        "disproven",
                        sketch=f"the declared domain admits the {spelling} "
                               f"spelling of {param} but a raising type "
                               f"guard rejects it",
                        counterexample=f"{param} = {caster(v)!r} raised "
                                       f"{type(exc).__name__} at the type "
                                       f"guard on line {line}",
                        meta={"mathema.witness_executed": True})
            return None   # structure says rejected, runtime disagrees
    return None


def _enum_spelling_probe(fn, facts, cj, domain: dict, rng: random.Random,
                         trials: int, target: str, enum_cls):
    """Intent:
        is_representation_safe on an Enum parameter: at each member,
        the call with the member against the call with the member's
        value, the one real cross-type spelling. The value spelling is
        outside the annotation, so f may refuse it (a raise); a value
        it returns must agree with the member's and keep the return
        type f declares. The first member that breaks this is the
        witness.
    """
    import inspect
    import typing
    raw = inspect.unwrap(fn)
    try:
        declared = typing.get_type_hints(raw).get("return")
    except Exception:
        declared = None
    members = list(enum_cls)
    if not members:
        return None
    state = {"i": 0}

    def agrees(a, b) -> bool:
        if a == b:
            return True
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            from ._tolerance import bare
            tol = (bare(cj.tolerance, "is_representation_safe")
                   if cj.tolerance is not None else 1e-9)
            return abs(float(a) - float(b)) <= tol
        return False

    def trial(args):
        member = members[state["i"] % len(members)]
        state["i"] += 1
        outcomes = []
        for label, spelled in (("member", member), ("value", member.value)):
            try:
                with _pinned_float_env():
                    out = _call_with_target(raw, facts, target, args, spelled)
                outcomes.append((label, "returned", out))
            except Exception as exc:
                outcomes.append((label, "raised", type(exc).__name__))
        (_m, what_m, out_m), (_v, what_v, out_v) = outcomes
        if what_m == "raised":
            return (f"{target} = {member} is a member of {enum_cls.__name__} "
                    f"but the call raised {out_m}")
        if what_v == "raised":
            return True
        if not agrees(out_m, out_v):
            return (f"{target} = {member} returned {out_m!r} but the value "
                    f"spelling {member.value!r} returned {out_v!r}")
        if isinstance(declared, type) and not isinstance(out_v, declared):
            return (f"{target} = {member.value!r} returned {out_v!r} "
                    f"({type(out_v).__name__}) where f declares -> "
                    f"{declared.__name__}")
        return True

    return _probe_trials(fn, facts, target, domain, rng,
                         max(trials, len(members)), trial)


def _enforced_likeness(fn) -> dict:
    """Intent:
        `{param: (likeness, for_each)}` the likeness guard of an
        `enforce_domain` wrapper holds, found on `fn` or on a function
        it wraps (`__wrapped__`, followed a few links); empty when no
        such wrapper is reached.
    """
    from .authoring import _built_by_enforcement
    for _ in range(16):
        if fn is None:
            break
        if _built_by_enforcement(fn):
            return dict(getattr(fn, "__mathema_enforced_likeness__", None) or {})
        try:
            fn = getattr(fn, "__wrapped__", None)
        except Exception:
            break
    return {}


def _representation_probe(fn, facts, cj, domain: dict, rng: random.Random,
                          trials: int):
    """Empirical half of is_representation_safe[param]: at each
    integral mathematical point the domain contains, call fn with
    every machine spelling of that value (int, float, and bool at 0/1)
    and demand what the declared representation policy demands;
    admitted spellings must all return math-equal results (an
    admitted spelling raising, or two admitted spellings diverging
    past tolerance, falsifies with the pair as witness), and a
    policy-excluded spelling (2.0 for `n: int`, or True) may raise, or
    return a value that agrees with the admitted spelling's and keeps
    the return type f declares (a float where f declares `-> int`
    falsifies). The bool spelling is left out where the
    `enforce_domain` wrapper guards the parameter as a likeness other
    than a flag, so every draw lies inside the guard. What runs here is
    what mypy cannot ask: whether f(2), f(2.0), and f(True) AGREE."""
    from .grammar import domain_contains
    from .hazards import _spelling_values, not_a_number
    from .runtime_types import enum_parameters
    target = cj.lhs
    if target not in facts.params:
        return None
    if facts.param_kinds.get(target) in SEQUENCE_KINDS:
        return None
    enum_cls = enum_parameters(fn).get(target)
    if enum_cls is not None:
        return _enum_spelling_probe(fn, facts, cj, domain, rng, trials, target, enum_cls)
    reason = not_a_number(facts, target, "is_representation_safe")
    if reason is not None:
        return ("unknown", 0, reason)
    bounds = domain.get(target)
    values = _spelling_values(bounds)
    if not values:
        return None
    from ._tolerance import bare
    tol = (bare(cj.tolerance, "is_representation_safe")
           if cj.tolerance is not None else 1e-9)
    # the return type f declares, read from its annotation
    import inspect
    import typing
    try:
        declared = typing.get_type_hints(inspect.unwrap(fn)).get("return")
    except Exception:
        declared = inspect.signature(fn).return_annotation
    declared_int = declared is int or declared == "int"
    # the bool spelling is drawn unless the enforce_domain wrapper holds
    # the parameter to likenesses none of which is a flag
    held = _enforced_likeness(fn).get(target)
    draws_bool = held is None or "flag" in held[0]

    def admitted(value) -> bool:
        try:
            return domain_contains(value, bounds)
        except Exception:
            return False

    state = {"idx": 0}

    def trial(args):
        v = values[state["idx"] % len(values)]
        state["idx"] += 1
        spellings = [("int", int(v)), ("float", float(v))]
        if v in (0, 1) and draws_bool:
            spellings.append(("bool", bool(v)))
        outcomes = []
        for label, spelled in spellings:
            try:
                with _pinned_float_env():
                    out = _call_with_target(fn, facts, target, args, spelled)
                outcomes.append((label, spelled, "returned", out))
            except Exception as exc:
                outcomes.append((label, spelled, "raised",
                                 type(exc).__name__))
        def agrees(a, b) -> bool:
            from .probing import values_agree
            if _is_array_like(a) or _is_array_like(b):
                # an array or Series result compares element by element
                return bool(values_agree(a, b, tol, 0.0))
            if a == b:
                return True
            if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
                return False
            if a != a and b != b:
                return True   # both NaN: the same missing outcome
            try:
                return abs(float(a) - float(b)) <= tol
            except (OverflowError, ValueError):
                return False

        reference = None
        for label, spelled, what, out in outcomes:
            if admitted(spelled):
                if what == "raised":
                    return (f"{target} = {spelled!r} (the {label} spelling) "
                            f"is admitted by the declared domain but the "
                            f"call raised {out}")
                if reference is None:
                    reference = (label, spelled, out)
                elif not agrees(out, reference[2]):
                    return (f"f at {target} = {v} diverges across machine "
                            f"spellings: the {reference[0]} spelling "
                            f"returned {reference[2]!r} but the {label} "
                            f"spelling returned {out!r}")
            elif what == "returned":
                # a spelling the domain excludes may be refused (a raise)
                # or answered; an answer must agree with the in-domain
                # spelling's value and keep the return type f declares
                if reference is not None and not agrees(out, reference[2]):
                    return (f"f at {target} = {v} diverges across "
                            f"machine spellings: the {reference[0]} "
                            f"spelling returned {reference[2]!r} but "
                            f"the {label} spelling returned {out!r}")
                if declared_int and (isinstance(out, bool)
                                     or not isinstance(out, int)):
                    return (f"{target} = {spelled!r} returned {out!r} "
                            f"({type(out).__name__}) where f declares -> int")
        return True

    rounds = max(len(values), min(trials, len(values) * 4))
    return _probe_trials(fn, facts, target, domain, rng, rounds, trial)


def _builtin_probe(fn, facts, cj, domain: dict, rng: random.Random,
                   trials: int):
    """Empirical half of is_number_set_safe[param]: trials at the domain
    edges of every restricted builtin the parameter is actually passed
    to (log's zero, asin/acos's unit endpoints, sqrt's negatives,
    factorial's negative and non-integer neighbours), clipped to the
    declared domain. A raise or non-finite return at an admitted point
    falsifies; a clean run holds (n)."""
    from .hazards import (_SAFE_RANGE, _admitted_spelling,
                          _restricted_domain_targets)
    target = cj.lhs
    if target in facts.params:
        from .hazards import not_a_number
        reason = not_a_number(facts, target, "is_number_set_safe")
        if reason is not None:
            return ("unknown", 0, reason)
    names = _restricted_domain_targets(fn, facts).get(target)
    if not names:
        return None
    bounds = domain.get(target)

    candidates: list = []
    for name in sorted(names):
        if name == "factorial":
            raw = [-1.0, 0.5, -0.5]
        else:
            lo, lo_incl, hi, hi_incl = _SAFE_RANGE[name]
            raw = []
            if not math.isinf(lo):
                raw += ([] if lo_incl else [lo]) + [lo - 1e-6, lo - 1.0]
            if not math.isinf(hi):
                raw += ([] if hi_incl else [hi]) + [hi + 1e-6, hi + 1.0]
        for cand in raw:
            spelled = _admitted_spelling(cand, bounds)
            if spelled is not None and spelled not in candidates:
                candidates.append(spelled)
    return _hazard_value_probe(
        fn, facts, cj, domain, rng, trials, candidates,
        lambda value, what: (f"{target} = {_fmt_coordinate(value)} is admitted by the "
                             f"declared domain but lies outside a "
                             f"restricted builtin's own real domain "
                             f"({', '.join(sorted(names))}): the call "
                             f"{what}"))


# --- is_missing_safe[param]: does the function's runtime behavior on a
# missing input honor the declared domain's missing-value policy?
# Missing is included by default; an explicit \ {∅} exclusion is only an
# assertion until the function demonstrably rejects missing input;
# this family is the mechanism that lets a claim actually earn the
# narrower domain. Tests literal NaN-in behavior only: a domain-invalid
# *non-NaN* input that produces NaN downstream is is_pole_safe/
# is_number_set_safe territory, a separable code path (verified empirically
# against numpy: NaN-in never raises even under seterr(all='raise'),
# while domain-invalid inputs go through a different, global-state-
# dependent path). ---------------------------------------------------


def _is_missing_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                            relation: str, domain: dict | None = None,
                            tolerance: float | None = None):
    """Intent:
        The structural half of is_missing_safe[param]: proven when the
        declared domain excludes missing for param AND fn's own body
        guards BOTH missing spellings (NaN and None) with explicit
        raising checks; when the domain includes missing (the default)
        but a raising guard names a spelling, the function is called
        with that spelling: disproven with the executed raise as the
        witness, else the uncorroborated undecided; undecided (None)
        otherwise, a guard covering only
        one spelling leaves the other to the runtime probe, which
        settles what structure alone can't.

    Notes:
        rhs_src/relation/tolerance are unused, kept for protocol
        uniformity with the other derive-route families. `lhs_src` is
        param itself, same as is_pole_safe/is_number_set_safe. This reads
        only what is actually written in the source: no guard is never
        evidence of acceptance, and a guard is never assumed to cover
        spellings it doesn't test; either gap stays undecided rather
        than guessed.
    """
    from .symbolic import ProofResult
    from .domain import missing_included
    from .hazards import _missing_guard_coverage
    param = lhs_src
    if param not in facts.params:
        return None
    domain = domain or {}
    included = missing_included(domain.get(param))
    coverage = _missing_guard_coverage(facts).get(param, set())
    if not included and coverage >= {"nan", "none"}:
        return ProofResult("proven",
                           sketch=f"{param}'s declared missing-value exclusion is "
                                  "enforced by explicit raising guards for both "
                                  "missing spellings (NaN and None)")
    if included and coverage:
        # a raising guard is a policy: the function rejects the missing
        # values it tests for, on purpose (R20)
        from .hazards import _missing_guard_line
        spellings = [(label, value) for key, label, value in
                     (("nan", "nan", float("nan")), ("none", "None", None))
                     if key in coverage]
        raised = []
        for label, value in spellings:
            what, _calls = _executed_family_witness(fn, facts, param, value,
                                                    domain)
            if what is None or not what.startswith("raised "):
                return None
            raised.append(what[len("raised "):])
        line = _missing_guard_line(facts, param)
        exc = raised[0] if len(set(raised)) == 1 else " or ".join(dict.fromkeys(raised))
        words = " and ".join(label for label, _v in spellings)
        return ProofResult(
            "proven",
            sketch=(f"{words} {'are' if len(spellings) > 1 else 'is'} "
                    f"rejected by the guard"
                    + (f" on line {line}" if line else "")
                    + f" (raises {exc}); that counts as a policy, "
                      f"`missing(f, {param}) raises({exc})`"),
            meta={"mathema.witness_executed": True})
    return None


def _missing_probe(fn, facts, cj, domain: dict, rng: random.Random,
                   trials: int):
    """Runtime half of is_missing_safe[param]: call fn with a literal
    NaN and a literal None for the claim's own parameter (every other
    parameter freshly sampled inside the declared domain), alternating
    spellings, and check the behavior against the domain's resolved
    missing policy; excluded means every call must raise (whichever
    spelling), included (the default) means no call may raise. The
    two missing spellings only, never a domain-invalid ordinary
    number: missing-in and domain-invalid-producing-NaN are separable
    code paths, and the latter belongs to is_pole_safe/
    is_number_set_safe. Returns (verdict, n_checked, counterexample) or
    None to decline."""
    from .domain import missing_included
    from .types import missing_policy_from_signature
    from ._missing_words import value_shown
    target = cj.lhs
    if target not in facts.params:
        return None
    if facts.param_kinds.get(target) not in ("scalar", "unknown"):
        return None
    included = missing_included(domain.get(target))
    # only the missing values the parameter's type admits are tried: a
    # float is never None
    policy = missing_policy_from_signature(fn).get(target)
    spellings = [("nan", float("nan"))] if (policy is None or policy.members) else []
    if policy is None or policy.absent:
        spellings.append(("None", None))
    if not spellings:
        return None
    annotation = None
    try:
        import inspect
        ann = inspect.signature(fn).parameters[target].annotation
        if ann is not inspect.Parameter.empty:
            from ._annotation_text import annotation_text
            annotation = annotation_text(ann)
    except (TypeError, ValueError, KeyError):
        annotation = None
    state = {"idx": 0}
    returned: dict = {}

    def trial(args):
        label, missing_value = spellings[state["idx"] % len(spellings)]
        state["idx"] += 1
        try:
            value = _call_with_target(fn, facts, target, args, missing_value)
        except Exception as exc:
            if included:
                name = type(exc).__name__
                if label == "None":
                    why = ("the parameter is unannotated" if annotation is None
                           else f"{target} is {annotation}")
                    fix = (f"Annotate {target} as float to exclude None, or state "
                           f"`absent(f, {target}) raises({name})`."
                           if annotation is None else
                           f"Handle None in f, or state `absent(f, {target}) "
                           f"raises({name})`.")
                    return (f"f raised {name} at {target} = None, and the claim "
                            f"admits None for {target} ({why}). {fix}")
                return (f"f raised {name} at {target} = nan, and {target}'s type "
                        f"admits nan. State `missing(f, {target}) raises({name})`, "
                        f"or make f return a value there.")
            returned.setdefault(label, _Raised(type(exc).__name__))
            return True
        if not included:
            return (f"f returned {value_shown(value)} at {target} = {label}, but "
                    f"the claim excludes it; guard {target} in f so the exclusion "
                    f"holds, or remove the exclusion")
        returned.setdefault(label, value)
        return True

    result = _probe_trials(fn, facts, target, domain, rng,
                           max(trials // 4, 8), trial)
    verdict, checked, cx = result
    if verdict == "holds" and len(facts.params) == 1:
        # exhaustive coverage: the missing values the type admits are one
        # call each, and with no other parameter to vary, calling the
        # function at each IS every case
        return ("proven", checked, None,
                _missing_safe_sketch(fn, facts, target, returned, policy))
    return result


class _Raised:
    """What a call at a missing value raised, for a sketch."""

    def __init__(self, name: str) -> None:
        self.name = name


def _missing_safe_sketch(fn, facts, target: str, returned: dict, policy) -> str:
    """What the function did at each missing value its parameter admits,
    for a proven `is_missing_safe`: `x: None and nan both return 0.0
    (the guard on line 2 replaces them), so f drops missing and absent
    input; every case was called`."""
    from .hazards import _missing_guard_line
    from ._missing_words import value_shown
    values = list(returned.values())
    labels = list(returned)
    all_values = values and not any(isinstance(v, _Raised) for v in values) and all(
        v == v and v is not None for v in values
        if isinstance(v, (int, float)) or v is None)
    same = len({value_shown(v) for v in values}) == 1
    if len(labels) > 1 and same and all_values:
        line = _missing_guard_line(facts, target, raising=False)
        where = f" (the guard on line {line} replaces them)" if line else ""
        return (f"{' and '.join(labels)} both return "
                f"{value_shown(values[0])}{where}, so f drops missing and absent "
                f"input; every case was called")
    parts = []
    for label, value in returned.items():
        if isinstance(value, _Raised):
            parts.append(f"{label} is rejected (f raises {value.name}), as the claim's "
                         f"exclusion says")
            continue
        shown = value_shown(value)
        if shown == label:
            pair = "missing in, missing out" if label != "None" else "absent in, absent out"
            parts.append(f"{label} comes back as {shown} ({pair})")
        else:
            parts.append(f"{label} returns {shown}")
    text = ", and ".join(parts)
    if policy is not None and not policy.absent:
        text += f", and {target} is a {policy.slot_type}, so it is never None"
    return text + "; every case was called"


class _NamedClaimFamily:
    """One `ClaimFamily` per base claim name, registered below,
    can_handle matches on the claim's own name alone (the registry key
    already did the real matching; this stays uniform with a
    shape-based family's own can_handle signature rather than
    special-casing name-keyed families)."""

    def __init__(self, base_name: str, routes: dict):
        self._base_name = base_name
        self._routes = routes

    def can_handle(self, fn, facts, claim_name: str) -> bool:
        return claim_name.startswith(self._base_name)

    def routes(self) -> dict:
        return self._routes


def _guarded_safety_derive(derive, outside_domain: bool = False,
                           examined: bool = False):
    """Wrap a safety member's derive half in the family verdict
    contract: a disproof must carry a concrete counterexample (a
    safety falsification without a witness is not evidence), and the
    status vocabulary is closed. A violation raises; it is a family
    implementation bug, never a claim outcome.

    The claim's premises (`assumption`) reach the derive half as a
    narrower domain (`_premises.narrowed_domain`): each conjunct that
    bounds one scalar parameter by a number narrows that parameter's
    interval, so a proof covers the premise region and a disproof's
    witness lies inside it. When some conjunct cannot be folded in, a
    proof over the wider domain still covers the premise region, but a
    disproof's witness may lie outside it, so the disproof becomes
    undecided and the probe route decides over admitted points. A
    member whose trials set its own parameter outside the domain
    (`outside_domain`) keeps that parameter's declared bound. A member
    decided by examining the source (`examined`) disproves with a site
    in the source, not a point to run the code at; only mathema's own
    members are read so."""
    def run(fn, facts, lhs_src, rhs_src, relation, domain=None,
            tolerance=None, assumption=None):
        complete = True
        if assumption:
            from ._premises import narrowed_domain
            keep = frozenset({lhs_src.strip()}) if outside_domain \
                else frozenset()
            domain, complete = narrowed_domain(
                domain or {}, assumption, facts.param_kinds, keep=keep)
        proof = _families._guarded(derive, "route", derive, fn, facts, lhs_src,
                                   rhs_src, relation, domain=domain,
                                   tolerance=tolerance)
        return _families._contract(
            derive, lambda p: _safety_proof(
                p, complete, by_core=_families._is_core(derive),
                examined=examined,
                rerun=lambda cx: _ran_text_witness(
                    fn, facts, lhs_src.strip(), cx, domain,
                    outside_domain and _families._is_core(derive))), proof)
    return run


def _safety_proof(proof, complete: bool, by_core: bool = True,
                  examined: bool = False, rerun=None):
    """Intent:
        A safety member's derive answer held to the family verdict
        contract: None, or a `ProofResult` with a status of the closed
        vocabulary whose disproof carries its witness. A disproof over a
        domain the premises did not fully narrow (`complete` false) is
        undecided. Inside a check (`families._checking`), a disproof
        with no witness is the uncorroborated undecided
        (`_unwitnessed_family_disproof`), and so is one whose witness
        mathema did not execute (`corroboration.witness_was_run`; the
        route is mathema's own when `by_core`), its reason
        `corroboration.WITNESS_NOT_RUN`. A certified exact witness
        from mathema's own route stands: the check runs it
        (`gates._certified_exact_run`). So does the disproof of a member
        decided by examining the source (`examined`), whose witness is
        a site in the source rather than a point. A witness given as
        text that `rerun(counterexample)` runs through the call and
        reproduces stands, with the meta of that run.

    Raises:
        TypeError: the answer is neither None nor a `ProofResult`.
        ValueError: the answer breaks the contract, a disproof with no
            witness outside a check included.
    """
    _families._proof_or_none(proof)
    if proof is None:
        return None
    if proof.status == "disproven" and not complete:
        from .symbolic import ProofResult
        return ProofResult(
            "undecided",
            sketch=f"{proof.sketch}; the witness "
                   f"({proof.counterexample}) is not known to satisfy "
                   f"the claim's premises, so a falsification is left "
                   f"to execution at admitted points")
    if proof.status not in ("proven", "disproven", "undecided"):
        raise _families._BrokenValue(f"safety derive returned status "
                                     f"{proof.status!r}, not in the closed "
                                     f"proven/disproven/undecided vocabulary")
    if proof.status == "disproven" and not proof.counterexample \
            and _families._IN_CHECK.get():
        return _unwitnessed_family_disproof(proof.sketch)
    if proof.status == "disproven" and not proof.counterexample:
        raise _families._BrokenValue("safety derive disproved without a concrete "
                                     "counterexample, a safety falsification "
                                     "must carry its witness")
    if proof.status == "disproven" and _families._IN_CHECK.get() \
            and not examined:
        from .corroboration import WITNESS_NOT_RUN, witness_was_run
        meta = proof.meta or {}
        certified = by_core and bool(meta.get("mathema.witness_certified"))
        if not certified and not witness_was_run(meta, by_core):
            ran, why = (rerun(proof.counterexample) if rerun is not None
                        else (None, None))
            if ran is not None:
                import dataclasses
                kept = {k: v for k, v in meta.items()
                        if k not in ("mathema.witness_executed",
                                     "mathema.corroboration")}
                return dataclasses.replace(proof, meta={**kept, **ran})
            return _uncorroborated_family_disproof(
                proof.sketch or "the family disproved the claim",
                f"its counterexample ({proof.counterexample}) was not run"
                + (f" ({why})" if why else ""),
                reason=WITNESS_NOT_RUN)
    return proof


def split_probe_result(result) -> tuple:
    """Intent:
        A family probe's result as `(verdict, checked, cx, established,
        meta)`. The accepted forms are `(verdict, checked, cx)` and
        `(verdict, checked, cx, established)`, either one optionally
        followed by a mapping merged into the record's `meta`; a missing
        sketch or mapping comes back as `None`.
    Raises:
        TypeError: the result is not a sequence of elements.
        ValueError: the result has neither three nor four elements
        before the optional mapping.
    """
    from collections.abc import Iterable, Mapping
    if isinstance(result, (str, bytes, Mapping)) or not isinstance(result, Iterable):
        raise _families._BrokenType(f"a family probe returned "  # :draft
                                    f"{type(result).__name__}, not a tuple")
    items = tuple(result)
    count = len(items)
    meta = None
    if len(items) in (4, 5) and isinstance(items[-1], Mapping):
        meta, items = dict(items[-1]), items[:-1]
    if len(items) == 3:
        verdict, checked, cx = items
        established = None
    elif len(items) == 4:
        verdict, checked, cx, established = items
    else:
        raise _families._BrokenValue(f"a family probe returned {count} "
                                     f"elements; expected (verdict, checked, cx), "
                                     f"optionally with an established sketch, then "
                                     f"optionally a meta mapping")
    return verdict, checked, cx, established, meta


def _runs_the_function(probe):
    """Intent:
        `probe`, a built-in probe whose every falsification is a call of
        the function under check at its counterexample, or a child row
        of the nested check a roll-up runs, which holds its children to
        the same rule. Its falsified result carries
        `mathema.witness_executed` inside a check (`families._checking`);
        outside a check it answers as `probe` does.
    """
    @functools.wraps(probe)
    def run(*args, **kwargs):
        result = probe(*args, **kwargs)
        if result is None or not _families._IN_CHECK.get() \
                or tuple(result)[:1] != ("falsified",):
            return result
        verdict, checked, cx, established, meta = split_probe_result(result)
        return (verdict, checked, cx, established,
                {**(meta or {}), "mathema.witness_executed": True})
    return run


def _guarded_safety_probe(probe, outside_domain: bool = False):
    """Wrap a safety member's empirical half in the family verdict
    contract. Trials may falsify (with a witness), hold, decline, or
    report `unknown` (the member examined the function and could not
    settle it, a roll-up with an unsettled child); they may claim
    "proven" ONLY by returning the 4-tuple form (verdict, checked, cx,
    established) with a non-empty `established` sketch naming why the
    coverage was EXHAUSTIVE, the hazard class fully enumerated and
    every case observed. The verdict carries surety, so an established
    empirical examination proves; anything short of exhaustive
    coverage holds at best. A trailing meta mapping (see `split_probe_result`)
    passes through untouched. A contract violation raises, same
    as the derive guard."""
    def run(fn, facts, cj, domain, rng, trials):
        result = _families._guarded(probe, "route", probe, fn, facts, cj, domain,
                                    rng, trials)
        return _families._contract(probe, functools.partial(
            _safety_probe_result, by_core=_families._is_core(probe),
            rerun=lambda cx: _ran_text_witness(
                fn, facts, str(getattr(cj, "lhs", "") or "").strip(), cx,
                domain, outside_domain and _families._is_core(probe))), result)
    return run


def _safety_probe_result(result, by_core: bool = True, rerun=None):
    """Intent:
        A safety member's probe answer held to the family verdict
        contract (`_guarded_safety_probe`): None, or the result with a
        verdict of the closed vocabulary, a proof only with its
        established-coverage sketch and a falsification only with its
        witness. Inside a check (`families._checking`), a falsification
        with no witness is `unknown`, marked uncorroborated with the
        reason `corroboration.NO_WITNESS`, as a derive disproof with
        none is (`_unwitnessed_family_disproof`); one whose witness
        mathema did not execute (`corroboration.witness_was_run`; the
        probe is mathema's own when `by_core`) is the same `unknown`,
        its reason `corroboration.WITNESS_NOT_RUN`, unless
        `rerun(counterexample)` runs the text witness through the call
        and reproduces it, when the falsification stands with the meta
        of that run.

    Raises:
        ValueError: the answer breaks the contract, a falsification with
            no witness outside a check included.
    """
    if result is None:
        return None
    verdict, checked, cx, established, meta = split_probe_result(result)
    if verdict == "proven" and not established:
        raise _families._BrokenValue("safety trials claimed proven without an "
                                     "established-coverage sketch, sampling "
                                     "alone never proves; only an exhaustive "
                                     "examination (stated as such) does")
    if not isinstance(verdict, str) or verdict not in (
            "proven", "falsified", "holds", "skipped", "unknown"):
        raise _families._BrokenValue(f"safety probe returned verdict {verdict!r}, "
                                     f"outside the closed vocabulary")
    if verdict == "falsified" and not cx and _families._IN_CHECK.get():
        from .corroboration import NO_WITNESS
        return ("unknown", checked, None, None,
                {**(meta or {}), "mathema.corroboration": "uncorroborated",
                 "mathema.corroboration_reason": NO_WITNESS})
    if verdict == "falsified" and not cx:
        raise _families._BrokenValue("safety probe falsified without a concrete "
                                     "counterexample, a safety falsification "
                                     "must carry its witness")
    if verdict == "falsified" and _families._IN_CHECK.get():
        from .corroboration import unrun_witness_meta, witness_was_run
        if not witness_was_run(meta, by_core):
            ran, why = rerun(cx) if rerun is not None else (None, None)
            if ran is not None:
                kept = {k: v for k, v in (meta or {}).items()
                        if k not in ("mathema.witness_executed",
                                     "mathema.corroboration")}
                return (verdict, checked, cx, established, {**kept, **ran})
            said = (f"the family's counterexample ({cx}) was not run"  # :draft
                    + (f" ({why})" if why else "")
                    + ", and a falsification needs a run of the code that "
                      "shows it")
            return ("unknown", checked, said, None, unrun_witness_meta(meta))
    if meta is None:
        return (verdict, checked, cx, established)
    return (verdict, checked, cx, established, meta)


#: the safety families whose trials set their own parameter outside the
#: domain on purpose (a missing value, the empty sequence, a value past
#: the domain's edge, a string off the corpus): the premises hold every
#: other parameter, never the target itself
_OUTSIDE_DOMAIN_FAMILIES = frozenset({
    "is_missing_safe", "is_empty_safe", "excluded_outside_domain",
    "is_language_defined"})


class SafetyFamily(_NamedClaimFamily):
    """One computation-safety member: a claim family whose evidence
    concerns a hazard class (where the CODE's runtime behaviour can
    diverge from the mathematics) rather than the claim's own
    algebraic text.

    A member is assembled from injected parts: the derive half (a
    structural or symbolic proof), the optional probe half (targeted
    trials; its presence is what makes route="best" meaningful for
    the member), and the optional suggestion gate naming the
    parameters the member is structurally relevant for. Both halves
    run inside the family verdict contract (see the guards above)."""

    def __init__(self, base_name: str, *, derive, probe=None,
                 suggest_targets=None,
                 probe_route="probe:algorithmic",
                 whole_function: bool = False,
                 reserved: "str | None" = None,
                 examined_only: bool = False):
        family_routes = {"derive": _guarded_safety_derive(
            derive, outside_domain=base_name in _OUTSIDE_DOMAIN_FAMILIES,
            examined=examined_only and _families._is_core(derive))}
        if probe is not None:
            family_routes["probe:algorithmic"] = _guarded_safety_probe(
                probe, outside_domain=base_name in _OUTSIDE_DOMAIN_FAMILIES)
        super().__init__(base_name, family_routes)
        self._suggest_targets = suggest_targets
        # the subroute a positive/negative empirical verdict is stamped
        # with: the probe is still found under the "probe:algorithmic"
        # key, but a member whose mechanism is more specific (fuzz +
        # shrink -> "probe:minimal_example") names it here so the record
        # reflects the real mechanism.
        self.probe_route = probe_route
        # a member that examines the whole function at once: its `(f)`
        # spelling is adjudicated as one claim, not expanded into the
        # conjunction over every numeric parameter
        self.whole_function = whole_function
        # a member decided by examining the source alone: its derive half
        # always answers, and nothing about it runs the function
        self.examined_only = examined_only
        # a member defined but not adjudicated in this release: both
        # halves report `skipped` with this reason, so a claim naming it
        # is a known claim that is not yet decided, never a misspelling
        self.reserved = reserved

    def suggest_targets(self, fn, facts) -> list:
        """The parameters this member is structurally relevant for,
        the suggestion gate, empty when the member registers none."""
        if self._suggest_targets is None:
            return []
        gate = self._suggest_targets
        answer = _families._guarded(gate, "suggest_targets",
                                    lambda: _families._read_all(gate(fn, facts)))
        return sorted(_families._contract(gate, _families._target_names, answer,
                                          "suggest_targets"))

    def suggested_route(self) -> str:
        """The route a suggestion for this member declares, read off
        what the member actually registers: a member with an empirical
        half cascades ("best"); a derive-only member never pretends
        a fallback exists."""
        return ("best" if "probe:algorithmic" in self._routes else "derive")


_WITNESS_BASES = (0.0, 1.0, -1.0, 2.0, 0.5, 3.0, -2.0)
_WITNESS_OFFSETS = (0.0, 0.5, -0.5, 1.0, -1.0, 1e-3, -1e-3)
_WITNESS_SCALAR_KINDS = frozenset({"scalar", "int", "unknown"})
_WITNESS_MAX_POINTS = 400
_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">="})


def _gap_satisfies(rel: str, gap_value: float) -> "bool | None":
    """Intent:
        Whether `lhs rel rhs` holds, given `gap_value = lhs - rhs`, or
        None when the gap is too close to zero for the reading to be
        trusted without being exactly zero.
    """
    if gap_value != 0.0 and abs(gap_value) < 1e-12:
        return None
    return {"==": gap_value == 0.0, "!=": gap_value != 0.0,
            "<": gap_value < 0.0, "<=": gap_value <= 0.0,
            ">": gap_value > 0.0, ">=": gap_value >= 0.0}.get(rel)


def _gap_at(gap, point: dict) -> "float | None":
    """Intent:
        The numeric value of a sympy expression at `point` (parameter
        name to number), or None when it is not a finite real number.
    """
    import sympy as _sympy
    try:
        value = gap.subs({s: _sympy.Float(point[s.name])
                          for s in gap.free_symbols if s.name in point}).evalf()
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if value.free_symbols or not value.is_real or not value.is_finite:
        return None
    return float(value)


def _definedness_witness(fn, facts, gaps: list, says_defined, domain,
                         premises: list,
                         working: bool = False) -> "tuple[dict | None, int]":
    """Intent:
        A concrete point where the real `fn` disagrees with a
        definedness claim: it raises where `says_defined(point)` is
        True, or returns where it is False. Returns `(point, executed)`,
        `point` None when no candidate reproduces, `executed` the number
        of candidate calls actually made.

    Notes:
        Candidates come in two passes, each executed as it is produced
        so the search stops at the first witness: a small grid of base
        values, then points around the zero sets of `gaps` (sympy
        expressions over the parameter symbols: the computed region's
        guards and the stated region), each gap solved for one
        parameter with the others held at a base value, the solution
        offset a little each way. A candidate must lie in `domain` and
        satisfy every premise in `premises` (sympy `(gap, relation)`
        pairs). Only scalar parameters are searched, and only a
        function whose signature binds them. With `working`, a call the
        function's own guard rejects (`deliberate_raise`) is outside its
        working domain and no trial. A call that overflows (other than
        by a raise the body writes), or returns an infinity or a nan
        `_nonfinite_cause` does not read as no value, is no trial
        either. The whole search runs under the fast
        wall-clock cap; a cap that fires ends it.
    """
    import itertools

    import sympy as _sympy

    from ._timeout import FAST_TIMEOUT_SECONDS as _FAST
    from .conjecture import deliberate_raise
    from ._timeout import _with_timeout as _capped
    from .domain import domain_contains

    params = list(facts.params)
    kinds = {p: facts.param_kinds.get(p, "unknown") for p in params}
    if not params or any(k not in _WITNESS_SCALAR_KINDS for k in kinds.values()):
        return None, 0
    from .runtime_types._receivers import method_receiver
    receiver = method_receiver(fn)
    if receiver is not None and receiver[0] == params[0]:
        # a method's receiver is an instance of its class, never a number
        return None, 0
    try:
        signature = callable_signature(fn)
        signature.bind(**{p: 0 for p in params})
    except (TypeError, ValueError):
        return None, 0

    def grid():
        for base in _WITNESS_BASES:
            yield {p: base for p in params}
        for p in params:
            for value in _WITNESS_BASES:
                yield {**{q: 1.0 for q in params}, p: value}

    def near_zero_sets():
        for base in _WITNESS_BASES:
            for gap in gaps:
                for p in params:
                    sym = _sympy.Symbol(p, real=True)
                    if sym not in gap.free_symbols:
                        continue
                    held = gap.subs({_sympy.Symbol(q, real=True): base
                                     for q in params if q != p})
                    try:
                        roots = _sympy.solve(held, sym)
                    except (NotImplementedError, ValueError, TypeError):
                        continue
                    for root in roots:
                        if not getattr(root, "is_real", False) or root.free_symbols:
                            continue
                        for off in _WITNESS_OFFSETS:
                            yield {**{q: base for q in params},
                                   p: float(root) + off}

    def admitted(point: dict) -> bool:
        for p, v in point.items():
            if domain and p in domain:
                try:
                    if not domain_contains(v, domain[p]):
                        return False
                except (TypeError, ValueError):
                    return False
        for gap, rel in premises:
            value = _gap_at(gap, point)
            if value is None or _gap_satisfies(rel, value) is not True:
                return False
        return True

    from .probing import _bound_is_complex
    from .symbolic._partiality import returns_complex
    # over real arguments a complex result is no value, unless f's own
    # return annotation admits a complex number
    real_only = not any(_bound_is_complex(b) for b in (domain or {}).values()) \
        and not returns_complex(fn)
    executed = 0
    caught: dict = {}

    def search():
        nonlocal executed
        seen: set = set()
        for point in itertools.chain(grid(), near_zero_sets()):
            point = {p: (float(round(v)) if kinds[p] == "int" else v)
                     for p, v in point.items()}
            key = tuple(point[p] for p in params)
            if key in seen:
                continue
            seen.add(key)
            if len(seen) > _WITNESS_MAX_POINTS:
                return None
            if not admitted(point):
                continue
            claimed = says_defined(point)
            if claimed is None:
                continue
            call = {p: (int(v) if kinds[p] == "int" else v)
                    for p, v in point.items()}
            executed += 1
            try:
                out = _exits.call(fn, **call)
            except Exception as exc:
                if working and deliberate_raise(exc, fn):
                    # the function's own guard: outside its working
                    # domain, no trial
                    continue
                out, raised = None, exc
                returned = False
                from .authoring import RangeError
                caught["range"] = isinstance(exc, RangeError)
            else:
                raised = None
                caught["range"] = False
                returned = _has_value(out, None) and not (
                    real_only and isinstance(out, complex) and out.imag != 0)
            if not returned and (
                    (raised is None and _holds_infinity_or_nan(out))
                    or (raised is not None and not _no_overflow(None, raised)
                        and not deliberate_raise(raised, fn))) \
                    and _nonfinite_cause(fn, out, raised, (), call) != "no value":
                # an overflow of the computation, or an infinity or a nan
                # nothing tells from one: the point shows no missing value
                continue
            if returned != claimed:
                return call
        return None

    try:
        found = _capped(search, _FAST)
    except TimeoutError:
        found = None
    if found is not None and caught.get("range"):
        found = _RangeCaught(found)
    return found, executed


class _RangeCaught(dict):
    """A definedness witness whose call raised enforce_range's
    RangeError: its counterexample says the range violation was
    caught."""


def _witness_text(point: dict, facts) -> str:
    """A definedness witness as its counterexample text."""
    from .gates import _fmt_point
    text = _fmt_point(point, list(facts.params))
    if isinstance(point, _RangeCaught):
        text = f"{text}: f raised RangeError, range violation caught"
    return text


def _working_bounds(fn, domain: "dict | None") -> dict:
    """Intent:
        The claim's domain with each parameter `@enforce_domain` guards
        cut to the guard's interval, where both are plain intervals:
        the working domain the bare `is_defined` reads.
    """
    from .domain import Interval
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    out = dict(domain or {})
    for p, guard in enforced.items():
        here = out.get(p)
        if here is None:
            out[p] = guard
            continue
        if isinstance(here, tuple) and isinstance(guard, tuple) \
                and len(here) == 2 and len(guard) == 2:
            lo = max(here[0], guard[0])
            hi = min(here[1], guard[1])
            if lo <= hi:
                out[p] = Interval(lo, hi,
                                  getattr(here if here[0] >= guard[0]
                                          else guard, "closed_lo", True),
                                  getattr(here if here[1] <= guard[1]
                                          else guard, "closed_hi", True))
    return out


def _every_link_holds(rels: list, domain: dict) -> bool:
    """Whether every relation holds at every point of the domain box."""
    from .symbolic._proof_support import _relational_truth_over_domain
    if not domain:
        return False
    for rel in rels:
        params = {str(sym): sym for sym in rel.free_symbols}
        if not params or not all(name in domain for name in params):
            return False
        try:
            if _relational_truth_over_domain(rel, domain, params) is True:
                continue
        except Exception:
            return False
        if not _holds_on_open_interval(rel, domain):
            return False
    return True


def _holds_on_open_interval(rel, domain: dict) -> bool:
    """Intent:
        Whether a relation in one parameter holds at every point of that
        parameter's interval read with its open ends excluded: `ratio > 0`
        holds on `(0, 10]` though not on `[0, 10]`. False when the
        relation reads more than one parameter, the bound is not an
        interval with an open end, or the containment is not settled
        within the fast wall-clock cap.
    """
    import sympy as _sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    free = list(rel.free_symbols)
    if len(free) != 1:
        return False
    bound = domain.get(str(free[0]))
    closed_lo = getattr(bound, "closed_lo", True)
    closed_hi = getattr(bound, "closed_hi", True)
    if closed_lo and closed_hi:
        return False
    try:
        lo, hi = float(bound[0]), float(bound[1])
    except (TypeError, ValueError, IndexError):
        return False

    def contained():
        ends = [_sympy.Float(e) if math.isfinite(e)
                else (_sympy.oo if e > 0 else -_sympy.oo) for e in (lo, hi)]
        box = _sympy.Interval(ends[0], ends[1], not closed_lo, not closed_hi)
        real = _sympy.Symbol(str(free[0]), real=True)
        return bool(box.is_subset(rel.subs(free[0], real).as_set()))
    try:
        return _with_timeout(contained, FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return False
    except Exception:
        return False


def _certified_undefined_point(computed_rels: list, facts,
                               domain) -> "tuple[str, str, dict] | None":
    """Intent:
        `(witness text, certificate, point)`, `point` the witness as
        `{parameter: exact value as text}`, when some condition f needs in
        order to return provably fails somewhere in the domain, by
        certified interval arithmetic (`symbolic._prove._certified_guard`)
        around a solution of its boundary; None otherwise. Only a
        condition over one parameter is tried.
    """
    import sympy as _sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .symbolic._prove import _certified_guard
    fails = {"!=": _sympy.Eq, ">": _sympy.Le, ">=": _sympy.Lt,
             "<": _sympy.Ge, "<=": _sympy.Gt}
    for rel, gap in computed_rels:
        build = fails.get(rel)
        free = list(gap.free_symbols)
        if build is None or len(free) != 1:
            continue
        sym = free[0]
        name = str(sym)
        bound = (domain or {}).get(name)
        try:
            lo, hi = float(bound[0]), float(bound[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        try:
            roots = _with_timeout(
                lambda: _sympy.solveset(_sympy.Eq(gap, 0), sym,
                                        _sympy.Interval(lo, hi)),
                FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            continue
        except Exception:
            continue
        if not isinstance(roots, _sympy.FiniteSet):
            continue
        for root in roots:
            text = _certified_guard(build(gap, 0), {sym: root}, {name: sym},
                                    domain)
            if text is not None:
                return f"{name} = {root}", text, {name: str(root)}
    return None


def _witnessed_disproof(sketch: str, fn, facts, gaps, says_defined, domain,
                        premises, working: bool = False):
    """Intent:
        The is_defined disproof as it may be reported: `disproven` with
        the executed witness as its counterexample when one reproduces,
        otherwise `undecided` carrying the corroboration flags (and the
        unexecutable flag when no candidate could be called at all).
    """
    from .symbolic import ProofResult

    point, executed = _definedness_witness(fn, facts, gaps, says_defined,
                                           domain, premises, working)
    if point is not None:
        return ProofResult(
            "disproven", sketch=sketch,
            counterexample=_witness_text(point, facts),
            meta={"mathema.corroboration": "reproduced",
                  "mathema.witness_executed": True})
    meta = {"mathema.corroboration": "uncorroborated"}
    if executed == 0:
        meta["mathema.corroboration_unexecutable"] = True
        why = "no point in the domain could be executed"
    else:
        why = (f"no executed point reproduced it ({executed} points "
               f"checked in the domain)")
    return ProofResult(
        "undecided",
        sketch=f"{sketch}; derive found a disproof but {why}, and a "
               f"falsification needs a run of the code that shows it",
        meta=meta)


def _is_defined_working(fn, facts, bound, domain=None) -> bool:
    """Intent:
        Whether the bare `is_defined` is read over the working domain
        f's own guards leave. True when the claim (or its call) binds no
        domain any guard refuses a point of: a domain it binds is the
        domain, so where a guard (a conditional raise, an exit, a guard
        to a set of strings, `@enforce_domain`) refuses a call inside
        it, that call has no value and the working domain is not read.

    Notes:
        A refusal is ruled out only where it is shown: the guard's
        condition, over one bound parameter, has no solution in the
        bound domain; the bound strings all lie in the guard's set; the
        bound domain lies inside the enforced one. A guard whose
        condition does not lift, a raise branch true at every input and
        a body that raises before any return refuse somewhere in any
        bound domain.
    """
    import ast as _ast

    import sympy as _sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .conjecture import _body_always_raises, _own_guard_conditions
    from .domain import bound_to_sympy_set
    from .hazards import finite_guard_sets
    bound = set(bound or ()) & set(facts.params)
    if not bound:
        return True
    domain = domain or {}

    def as_set(b):
        try:
            return bound_to_sympy_set(b)
        except Exception:
            return None

    conds = _own_guard_conditions(fn, facts)
    listed = finite_guard_sets(facts)
    raises = facts.tree is not None and any(
        isinstance(n, _ast.Raise) for n in _ast.walk(facts.tree))
    if (raises and not conds and not listed) \
            or any(c is _sympy.true for c in conds) \
            or _body_always_raises(facts):
        return False
    for cond in conds:
        names = {str(sym) for sym in getattr(cond, "free_symbols", ())}
        if not names & bound:
            continue
        free = list(cond.free_symbols)
        region = as_set(domain.get(str(free[0]))) if len(free) == 1 else None
        if region is None:
            return False
        try:
            refused = _with_timeout(
                lambda c=cond, v=free[0], r=region: _sympy.solveset(c, v, r),
                FAST_TIMEOUT_SECONDS)
        except TimeoutError:
            return False
        except Exception:
            return False
        if refused is not _sympy.S.EmptySet:
            return False
    for p, allowed in listed.items():
        if p not in bound:
            continue
        here = domain.get(p)
        if not isinstance(here, (set, frozenset)) or not set(here) <= set(allowed):
            return False
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    for p, guard in enforced.items():
        if p not in bound or domain.get(p) is guard:
            continue
        here, admitted = as_set(domain.get(p)), as_set(guard)
        if here is None or admitted is None or not here.is_subset(admitted):
            return False
    return True


def _claim_bound(fn, domain) -> set:
    """The parameters a claim or its call binds a domain for; the domain
    `@enforce_domain` states is f's own guard, not a binding."""
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    return {p for p, b in (domain or {}).items()
            if b is not None and (p not in enforced or b is not enforced[p])}


def _enforced_refusal(fn, facts, domain: dict):
    """Intent:
        The `is_defined` disproof where a domain the claim binds reaches
        outside the domain `@enforce_domain` admits: the call at a point
        of the bound domain the decorator refuses, executed; `disproven`
        with that witness when it raises, None when no such point is
        found or the call returns.
    """
    import sympy as _sympy

    from .domain import bound_to_sympy_set
    from .symbolic import ProofResult
    enforced = getattr(fn, "__mathema_enforced_domain__", None) or {}
    for p, guard in enforced.items():
        bound = (domain or {}).get(p)
        if bound is None or bound is guard or p not in facts.params:
            continue
        try:
            outside = bound_to_sympy_set(bound) - bound_to_sympy_set(guard)
        except Exception:
            continue
        pieces = (outside.args if isinstance(outside, _sympy.Union)
                  else (outside,))
        for piece in pieces:
            if isinstance(piece, _sympy.Interval):
                point = (piece.start + piece.end) / 2 \
                    if piece.start.is_finite and piece.end.is_finite \
                    else None
            elif isinstance(piece, _sympy.FiniteSet) and piece.args:
                point = piece.args[0]
            else:
                point = None
            if point is None:
                continue
            what, _calls = _executed_family_witness(
                fn, facts, p, float(point), domain or {})
            if what is not None:
                return ProofResult(
                    "disproven",
                    sketch=f"is_defined: the claim's domain for {p} reaches "
                           f"outside the domain @enforce_domain admits, "
                           f"and the call there has no value",
                    counterexample=f"{p} = {_fmt_coordinate(float(point))}: "
                                   f"f {what}",
                    meta={"mathema.corroboration": "reproduced",
                          "mathema.witness_executed": True})
    return None


def _is_defined_derive(fn, facts, lhs_src: str, rhs_src: str,
                       relation: str, domain: dict | None = None,
                       tolerance: float | None = None,
                       assumption: list | None = None):
    """Intent:
        Region equivalence for a declared `is_defined` claim: the
        stated relation must match the freshly computed definedness
        region of the CURRENT body. Equivalent -> proven (drift-free);
        different -> disproven, with an executed witness (a point in
        the domain and premises where the real function raises though
        the claim says defined, or returns though the claim says it
        raises); else undecided with the fresh region in the sketch.
        The claim carries the domain and semantics; the live body
        validates it.

    Notes:
        Returns a ProofResult whenever the function has Python source:
        an is_defined claim must not fall through to the ordinary
        relation prover, whose reading (is the relation TRUE?) is a
        different question from region equivalence. A structural
        disproof no executed point reproduces comes back undecided with
        the corroboration flags (`_witnessed_disproof`). With no source
        (`facts.tree is None`) there is no body to compute a region
        from, and it declines (None); the probe half
        (`_is_defined_probe`) adjudicates by execution.
    """
    if facts.tree is None:
        return None
    if _may_return_undeclared_none(fn, facts):
        # a None under a return type that does not admit it is no value;
        # the region the body's raises carve says nothing about it, so
        # the calls decide
        return None
    import ast as _ast

    import sympy as _sympy

    from .grammar import normalize as _normalize
    from .symbolic import ProofResult
    from .symbolic._base import NotSymbolic, _expr_to_sympy

    region_gaps: list = []
    from .conjecture import _definedness_region_structured, guard_cut_texts
    from .symbolic._base import REL_TEXT as rel_of
    # the bare predicate reads the working domain: the function's own
    # guards cut it, and only a failure inside it counts (decision A);
    # a domain the claim binds for a parameter a guard reads is the
    # domain itself, and a guard refusing inside it is no value there
    bare = relation == "is_defined"
    working = bare and _is_defined_working(fn, facts,
                                           _claim_bound(fn, domain), domain)
    structured = _definedness_region_structured(fn, facts, region_gaps,
                                                working=working, domain=domain)
    cuts = guard_cut_texts(fn, facts) if working else []
    # every parameter the guards read has a domain the claim states
    import re as _re
    bound_here = _claim_bound(fn, domain)
    stated = bool(cuts) and all(
        p in bound_here for text in cuts for p in facts.params
        if _re.search(rf"\b{_re.escape(p)}\b", text))
    cut_text = (f" (its own guard raises where {' or '.join(cuts)}, which "
                f"refuses no point of the stated domain)" if cuts and stated
                else f" (its own guard raises where {' or '.join(cuts)}, "
                     f"which cuts the working domain)" if cuts else "")
    if working:
        domain = _working_bounds(fn, domain)
    computed = [f"{rel.lhs} {rel_of[type(rel)]} {rel.rhs}"
                for rel in structured]

    def to_expr(src: str):
        env = {p: _sympy.Symbol(p, real=True) for p in facts.params}
        try:
            value = _expr_to_sympy(_ast.parse(_normalize(src),
                                              mode="eval").body, env)
        except (NotSymbolic, SyntaxError):
            return None
        return None if isinstance(value, tuple) else value

    # the SAME structural region the suggestion and expansion read;
    # one source, so the family can never disagree with them
    computed_rels = [(rel_of[type(rel)], rel.lhs - rel.rhs)
                     for rel in structured]
    computed_gaps = [gap for _rel, gap in computed_rels]

    # the premises a witness must satisfy, as (gap, relation) pairs; a
    # premise with no numeric reading leaves no admissible witness
    premises: list = []
    for p_lhs, p_rel, p_rhs in assumption or ():
        p_l, p_r = to_expr(p_lhs), to_expr(p_rhs or "0")
        if p_l is None or p_r is None or p_rel not in _COMPARISONS:
            premises = [(_sympy.nan, "==")]
            break
        premises.append((p_l - p_r, p_rel))

    def disproof(sketch: str, gaps: list, says_defined):
        return _witnessed_disproof(sketch, fn, facts, gaps, says_defined,
                                   domain, premises, working=working)

    def incomplete(sketch: str, gaps: list, says_defined):
        # the computed region is not the whole definedness region: only
        # an executed disagreement decides
        point, _executed = _definedness_witness(fn, facts, gaps,
                                                says_defined, domain,
                                                premises, working=working)
        if point is not None:
            return ProofResult(
                "disproven", sketch=sketch,
                counterexample=_witness_text(point, facts),
                meta={"mathema.corroboration": "reproduced",
                      "mathema.witness_executed": True})
        return ProofResult(
            "undecided",
            sketch=f"is_defined: the definedness region of the current "
                   f"body is not known in full ({region_gaps[0]}), so "
                   f"the claim is left to execution")

    if relation == "is_defined":
        # the BARE predicate (`is_defined(f)` / `f is defined`) states
        # no region, so it reads as the other half of the overload:
        # f is defined EVERYWHERE. Proven when the body has no raise
        # region at all; falsified when it has one and a point in the
        # domain executes and raises. A stated region falls through
        # to the restriction reading below.
        refused = None if working else _enforced_refusal(fn, facts, domain)
        if refused is not None:
            return refused
        if region_gaps:
            return incomplete(
                "is_defined: f is not defined everywhere, an executed "
                "call has no value"
                + (", and it returns at most on " + " and ".join(computed)
                   if computed else ""),
                computed_gaps, lambda point: True)
        if not computed:
            return ProofResult(
                "proven",
                sketch=("is_defined: every call inside the "
                        + ("stated" if stated else "working")
                        + " domain returns, so f is defined on it"
                        + cut_text)
                if cuts else
                "is_defined: the body has no raise region, so "
                "every call returns and f is defined on the whole "
                "domain")
        if _every_link_holds(structured, domain):
            return ProofResult(
                "proven",
                sketch=f"is_defined: f returns wherever "
                       f"{' and '.join(computed)}, which holds over the "
                       f"whole domain, so f is defined on it{cut_text}")
        sketch = ("is_defined: f is not defined everywhere, it returns "
                  "only on " + " and ".join(computed)
                  + "; state that region to claim the restriction")
        result = disproof(sketch, computed_gaps, lambda point: True)
        if result.status == "undecided":
            certified = _certified_undefined_point(computed_rels, facts,
                                                   domain)
            if certified is not None:
                where, text, point = certified
                return ProofResult(
                    "disproven", sketch=f"{sketch}; {text}",
                    counterexample=where,
                    meta={"mathema.witness_certified": text,
                          "mathema.witness_point": point})
        return result

    stated_l, stated_r = to_expr(lhs_src), to_expr(rhs_src or "0")
    if stated_l is None or stated_r is None:
        return ProofResult("undecided", sketch="is_defined: the stated "
                           "region isn't expressible over the function's "
                           "own parameters")
    stated_gap = stated_l - stated_r

    def stated_says_defined(point: dict) -> "bool | None":
        value = _gap_at(stated_gap, point)
        return None if value is None else _gap_satisfies(relation, value)

    witness_gaps = computed_gaps + [stated_gap]
    if region_gaps:
        return incomplete(
            "is_defined: the stated region disagrees with the current "
            "body at an executed point",
            witness_gaps, stated_says_defined)
    if not computed:
        return disproof(
            "is_defined: the current body has no raise regions at "
            "all; every call returns, so the definedness region "
            "is the whole domain, not the stated restriction. "
            "Claim totality with the bare `is_defined(f)`, which "
            "states no region",
            witness_gaps, stated_says_defined)
    if not computed_rels:
        return ProofResult("undecided", sketch="is_defined: computed region "
                           "not comparable")
    mirror = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}
    from ._timeout import FAST_TIMEOUT_SECONDS as _FAST
    from ._timeout import _with_timeout as _capped

    def matches(comp_rel: str, comp_gap) -> bool:
        # note: a mirrored spelling (a >= b vs b <= a) compares with
        # the stated gap negated; == and != also accept the summed
        # form (A == -B states the same zero-set)
        gap = stated_gap
        if relation != comp_rel:
            if mirror.get(relation) == comp_rel:
                gap = -stated_gap
            else:
                return False
        try:
            diff = _capped(lambda: _sympy.simplify(gap - comp_gap), _FAST)
        except TimeoutError:
            raise
        except Exception:
            return False
        if diff == 0:
            return True
        if relation in ("==", "!="):
            try:
                summed = _capped(lambda: _sympy.simplify(gap + comp_gap),
                                 _FAST)
            except TimeoutError:
                raise
            except Exception:
                return False
            return summed == 0
        return False

    region_text = " and ".join(computed) if computed else "(empty)"
    for k, (comp_rel, comp_gap) in enumerate(computed_rels):
        try:
            if matches(comp_rel, comp_gap):
                part = ("" if len(computed_rels) == 1
                        else f" (conjunct {k + 1} of {len(computed_rels)})")
                # which conjunct of how many matched: an unindexed row
                # (which names the whole region) is proven by it only
                # when there is one, and a chained row's links must
                # cover them all
                return ProofResult(
                    "proven",
                    sketch=f"is_defined: the stated region matches the "
                           f"computed definedness region of the current "
                           f"body{part}, full region: {region_text}",
                    meta={"mathema.derive_route": "definedness_equivalence",
                          "mathema.definedness_conjunct":
                              [k + 1, len(computed_rels)]})
        except TimeoutError:
            raise
    # provable drift: same relation as some conjunct, constant offset
    for comp_rel, comp_gap in computed_rels:
        gap = stated_gap
        if relation != comp_rel:
            if mirror.get(relation) == comp_rel:
                gap = -stated_gap
            else:
                continue
        try:
            diff = _capped(lambda: _sympy.simplify(gap - comp_gap), _FAST)
        except Exception:
            continue
        if diff is not None and diff.is_number and diff != 0:
            return disproof(
                f"is_defined: the stated region provably differs "
                f"from the current body's computed definedness "
                f"region, fresh region: {region_text}",
                witness_gaps, stated_says_defined)
    undecided_sketch = (f"is_defined: couldn't decide equivalence with the "
                        f"computed region, fresh region: {region_text}")
    # an executed disagreement settles what the structural comparison
    # could not
    point, _executed = _definedness_witness(fn, facts, witness_gaps,
                                            stated_says_defined, domain,
                                            premises)
    if point is not None:
        return ProofResult(
            "disproven",
            sketch=f"is_defined: the stated region disagrees with the "
                   f"current body at an executed point, fresh region: "
                   f"{region_text}",
            counterexample=_witness_text(point, facts),
            meta={"mathema.corroboration": "reproduced",
                  "mathema.witness_executed": True})
    return ProofResult("undecided", sketch=undecided_sketch)


def _may_return_undeclared_none(fn, facts) -> bool:
    """Whether f's body can hand back None (a `return None`, a bare
    `return`, or a way to the end of the body with no return) while its
    return type does not declare it."""
    import ast as _ast

    from ._missing_words import declared_optional_return
    if declared_optional_return(fn):
        return False
    fdef = next((n for n in _ast.walk(facts.tree)
                 if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))), None)
    if fdef is None:
        return False

    def gives_none(value) -> bool:
        return value is None or (isinstance(value, _ast.Constant) and value.value is None)
    for node in _ast.walk(fdef):
        if isinstance(node, _ast.Return) and gives_none(node.value):
            return True
        if isinstance(node, _ast.IfExp) and (gives_none(node.body) or gives_none(node.orelse)):
            return True

    def always_leaves(block) -> bool:
        # every way through `block` ends at a return or a raise
        if not block:
            return False
        last = block[-1]
        if isinstance(last, (_ast.Return, _ast.Raise)):
            return True
        if isinstance(last, _ast.If):
            return always_leaves(last.body) and always_leaves(last.orelse)
        if isinstance(last, (_ast.With, _ast.AsyncWith)):
            return always_leaves(last.body)
        if isinstance(last, _ast.Try):
            return (always_leaves(last.body) or always_leaves(last.orelse)) \
                and all(always_leaves(h.body) for h in last.handlers)
        if isinstance(last, _ast.While) and isinstance(last.test, _ast.Constant) \
                and last.test.value is True:
            return True
        return False
    body = [st for st in fdef.body if not (isinstance(st, _ast.Expr)
                                           and isinstance(st.value, _ast.Constant)
                                           and isinstance(st.value.value, str))]
    return not always_leaves(body)


def _has_value(out, exc) -> bool:
    """Whether an executed call had a value: it returned, and the
    result is finite. A raise, a nan and an infinity are no value."""
    return exc is None and not _is_nonfinite(out)


def _no_overflow(out, exc) -> bool:
    """Whether an executed call stayed inside float range: it neither
    raised an OverflowError (or a FloatingPointError reporting an
    overflow) nor returned an infinity. A nan, a finite value and any
    other raise are not an overflow."""
    from .probing import holds_inf
    if exc is not None:
        return not (isinstance(exc, OverflowError)
                    or (isinstance(exc, FloatingPointError)
                        and "overflow" in str(exc).lower()))
    return not holds_inf(out)


#: the two region families (`conjecture.REGION_ROW_STRATA`): what an
#: executed call must do inside the stated region
_REGION_SAFE = {"is_defined": _has_value, "is_overflow_safe": _no_overflow}

#: the words the record uses for each outcome of a region family
_REGION_WORDS: dict = {
    "is_defined": {
        "bare": "so it is not defined on the whole domain",
        "outside": "a value outside the stated region",
        "sampled_bare": "{checked} executed points in the domain, each "
                        "returning a finite value",
        "sampled_conjunct": "{n_out} executed points outside the stated "
                            "conjunct returned no value and {n_in} were "
                            "sampled inside it, where the region's other "
                            "conjuncts decide",
        "sampled": "{n_in} executed points inside the stated region "
                   "returned a finite value and {n_out} outside it "
                   "returned no value",
    },
    "is_overflow_safe": {
        "bare": "so it is not overflow-safe on the whole domain",
        "outside": "no overflow outside the stated region",
        "sampled_bare": "{checked} executed points in the domain, none "
                        "overflowing",
        "sampled_conjunct": "{n_out} executed points outside the stated "
                            "conjunct overflowed and {n_in} were sampled "
                            "inside it, where the region's other conjuncts "
                            "decide",
        "sampled": "{n_in} executed points inside the stated region "
                   "returned without overflow and {n_out} outside it "
                   "overflowed",
    },
}


def _region_interval(region, symbol):
    """Intent:
        The real interval a one-parameter region describes, as
        `(lo, hi, closed_lo, closed_hi)` with infinite ends where the
        region is unbounded, or None when the region is not one
        interval in that symbol (another variable, a union, an
        unsolvable relation). Each conjunct is solved on its own under
        the fast wall-clock cap and the results intersected.
    """
    import sympy

    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    parts = list(region.args) if isinstance(region, sympy.And) else [region]
    hull = sympy.S.Reals
    for part in parts:
        if not isinstance(part, sympy.core.relational.Relational):
            return None
        if part.free_symbols != {symbol}:
            return None
        try:
            solved = _with_timeout(
                lambda: sympy.solveset(part, symbol, sympy.S.Reals),
                FAST_TIMEOUT_SECONDS)
        except Exception:
            return None
        hull = hull.intersect(solved)
    if not isinstance(hull, sympy.Interval):
        return None
    try:
        return (float(hull.inf), float(hull.sup),
                not hull.left_open, not hull.right_open)
    except (TypeError, ValueError):
        return None


def _squashed_link(link) -> tuple:
    """A `(lhs, relation, rhs)` link with the whitespace removed from
    each side, so two spellings of one link compare equal."""
    return tuple("".join(str(part or "").split()) for part in link)


def _overflow_safe_rows(fn, cj) -> "tuple[list, list, str]":
    """Intent:
        The recorded `is_overflow_safe` region of the function a claim
        is about, as `(links, texts, owner)`: its `(lhs, relation, rhs)`
        links, the texts the record quotes, and the name the note
        gives the function. Read from a library key's compendium rows
        and from the project's own `is_overflow_safe` claims adjudicated
        beside this one (`Conjecture.overflow_safe`); empty lists when
        neither records one.
    """
    from .compendium import computation_region, library_key_of
    from .conjecture import claim
    key = library_key_of(fn)
    links: list = []
    texts: list = []
    if key is not None:
        for row in computation_region(key, "is_overflow_safe"):
            for text in row["texts"]:
                try:
                    parsed = claim(text, name="is_overflow_safe")
                except Exception:
                    continue
                links.extend(parsed.links
                             or [(parsed.lhs, parsed.relation, parsed.rhs)])
                texts.append(text)
    # a link the compendium row and a sibling claim both state (the
    # row adjudicated beside this claim) is kept once
    seen = {_squashed_link(link) for link in links}
    for link in getattr(cj, "overflow_safe", ()) or ():
        if _squashed_link(link) in seen:
            continue
        seen.add(_squashed_link(link))
        links.append(link)
        lhs, rel, rhs = link
        texts.append(f"{lhs} {rel} {rhs}")
    owner = key if key is not None else str(getattr(fn, "__name__", "f"))
    return links, texts, owner


def _is_defined_reach(fn, cj, params: list, domain: dict, shapes: dict,
                      links: list, texts: list, owner: str):
    """Intent:
        How far an `is_defined` probe runs each scalar parameter, for any
        function: inside its recorded `is_overflow_safe` region (`links`,
        see `_overflow_safe_rows`) when one is recorded, since where the
        computation overflows is that claim's fact and not this one's;
        else to the claim's pseudo-infinity, else to the number
        representation's maximum; each intersected with the parameter's
        own declared bound. Returns `(reach, note)`: the per-parameter
        `(lo, hi)` the corners are taken from and outside which a draw
        is not a trial, and the text the record carries.
    """
    import math as _math

    import sympy

    from ._sampling import representation_reach
    from .compendium import _relation
    from .records import operational_range
    pinf = operational_range(cj)
    reach_max = representation_reach()
    default_lo, default_hi = (pinf if pinf is not None
                              else (-reach_max, reach_max))
    env = {p: sympy.Symbol(p, real=True) for p in params}
    regions: dict = {}
    for lhs, rel, rhs in links:
        try:
            region = _relation(lhs, rel, rhs, env)
        except Exception:
            continue
        for p in params:
            found = _region_interval(region, env[p])
            if found is None:
                continue
            lo, hi, c_lo, c_hi = regions.get(
                p, (-_math.inf, _math.inf, True, True))
            if found[0] > lo or (found[0] == lo and not found[2]):
                lo, c_lo = found[0], found[2]
            if found[1] < hi or (found[1] == hi and not found[3]):
                hi, c_hi = found[1], found[3]
            regions[p] = (lo, hi, c_lo, c_hi)
    reach: dict = {}
    for p in params:
        if shapes.get(p) is not None:
            continue
        ends = _interval_ends((domain or {}).get(p))
        lo, hi = ends if ends is not None else (-_math.inf, _math.inf)
        r_lo, r_hi, closed_lo, closed_hi = regions.get(
            p, (-_math.inf, _math.inf, True, True))
        lo, hi = max(lo, r_lo), min(hi, r_hi)
        if not closed_lo and lo == r_lo:
            lo = _math.nextafter(lo, _math.inf)
        if not closed_hi and hi == r_hi:
            hi = _math.nextafter(hi, -_math.inf)
        if _math.isinf(lo):
            lo = default_lo
        if _math.isinf(hi):
            hi = default_hi
        if lo <= hi:
            reach[p] = (lo, hi)
    if texts:
        note = (f"sampled inside the overflow-safe region of {owner} "
                f"({' and '.join(texts)})")
    elif pinf is not None:
        from .records import operational_infinity
        note = f"unbounded directions run to {operational_infinity(cj).render()}"
    else:
        note = (f"unbounded directions run to magnitude "
                f"{representation_reach():g}")
    return reach, note


def _compiled_links(links: list, params: list) -> list:
    """Intent:
        `(lhs, relation, rhs)` links compiled for evaluation at a point
        over `params`; [] when a link is not a comparison or reads a
        name outside `params`.
    """
    from .conjecture import _validate
    out: list = []
    for lhs, rel, rhs in links:
        if rel not in _COMPARISONS or not rhs:
            return []
        try:
            out.append((_validate(lhs, set(params), frozenset())[0], rel,
                        _validate(rhs, set(params), frozenset())[0]))
        except Exception:
            return []
    return out


def _divides_by_zero(fn, args, kwargs) -> bool:
    """Intent:
        Whether the call `fn(*args, **kwargs)` reaches a numpy division
        by zero: run again with numpy's divide error raised, it raises
        `FloatingPointError`. False without numpy, or when the call
        raises anything else.
    """
    np = sys.modules.get("numpy")
    if np is None:
        return False
    try:
        with np.errstate(divide="raise"):
            _exits.call(fn, *args, **kwargs)
    except FloatingPointError:
        return True
    except Exception:
        return False
    return False


def _nonfinite_cause(fn, out, raised, args, kwargs) -> "str | None":
    """Intent:
        What a call's missing value is, from positive evidence only:
        "overflow" for an overflow of the computation from finite inputs
        (an `OverflowError` or a `FloatingPointError` reporting one, a
        numpy overflow during the call, or the body read exactly at that
        point, helpers included, finite); "no value" for a value the
        mathematics does not have there (a numpy division by zero, a
        pole, or an exact reading that is itself infinite, a nan, or
        raises); None when the call returned an infinity or a nan and
        none of these tells which (`_exact_reading` cannot follow the
        body, no error and no numpy flag).
    """
    if raised is not None:
        if isinstance(raised, OverflowError) or (
                isinstance(raised, FloatingPointError)
                and "overflow" in str(raised).lower()):
            return "overflow"
        return "no value"
    if _numpy_overflows(fn, args, kwargs):
        return "overflow"
    if _divides_by_zero(fn, args, kwargs) or _numpy_invalid(fn, args, kwargs):
        return "no value"
    return _exact_reading(fn, args, kwargs)


def _numpy_invalid(fn, args, kwargs) -> bool:
    """Intent:
        Whether numpy reports an invalid operation (a square root of a
        negative, 0/0, the mean of nothing) during the call `fn(*args,
        **kwargs)`: run again with numpy's invalid error raised, it
        raises `FloatingPointError`. False without numpy, or when the
        call raises anything else.
    """
    np = sys.modules.get("numpy")
    if np is None:
        return False
    try:
        with np.errstate(invalid="raise", over="ignore", divide="ignore"):
            _exits.call(fn, *args, **kwargs)
    except FloatingPointError:
        return True
    except Exception:
        return False
    return False


def _holds_infinity_or_nan(out) -> bool:
    """Whether a returned value is, or holds, an infinity or a nan."""
    from .probing import holds_inf, holds_nan
    if out is None or isinstance(out, (bool, str)):
        return False
    try:
        return bool(holds_inf(out) or holds_nan(out))
    except Exception:
        return False


def _exact_reading(fn, args, kwargs) -> "str | None":
    """Intent:
        The body read exactly (`_exact_body.exact_callee`, the functions
        it calls read the same way) on the call's exact arguments, as
        evidence of what an infinity or a nan the call returned is:
        "overflow" when the reading's value is exact and finite (an int,
        a Fraction, a finite sympy real); "no value" when the body's own
        mathematics has none there (the reading raises ZeroDivisionError
        or ValueError, gives a sympy infinity or nan, or returns a float
        infinity or nan on a run that executed a write of one,
        `_run_writing_nonfinite`); None otherwise: the reading cannot
        follow the body (`NotExact`, an exact value past
        `_exact_body._EXACT_BITS`), it does not finish within the fast
        wall-clock cap, its own machinery fails (any other raise), or it
        returns a float the twin computed, finite or not.
    """
    from fractions import Fraction

    from . import _exact_body
    from ._exact_side import to_exact
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    twin = _exact_body.exact_callee(fn)
    try:
        exact_args = [to_exact(a) for a in args]
        exact_kwargs = {k: to_exact(v) for k, v in kwargs.items()}
        out, written = _with_timeout(
            lambda: _run_writing_nonfinite(
                lambda: twin(*exact_args, **exact_kwargs)),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    except _exact_body.NotExact:
        return None
    except (ZeroDivisionError, ValueError):
        return "no value"
    except Exception:
        return None
    if isinstance(out, bool):
        return None
    if isinstance(out, (int, Fraction)):
        return "overflow"
    if isinstance(out, float):
        if not math.isfinite(out) and written:
            return "no value"
        return None
    sympy = sys.modules.get("sympy")
    if sympy is not None and isinstance(out, sympy.Basic):
        if out.is_real and out.is_finite:
            return "overflow"
        if out in (sympy.oo, -sympy.oo, sympy.zoo, sympy.nan):
            return "no value"
    return None


def _writes_nonfinite(instruction, names: dict) -> bool:
    """Whether a bytecode instruction writes an infinity or a nan: it
    loads a name or attribute `inf`, `infinity` or `nan` (any case), a
    global of `names` holding a float infinity or nan, such a constant,
    or the text `"inf"`, `"infinity"` or `"nan"`."""
    op, value = instruction.opname, instruction.argval
    if op in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_GLOBAL", "LOAD_NAME",
              "LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_GLOBALS"):
        if isinstance(value, str) and value.lower() in _NONFINITE_WORDS:
            return True
        if op != "LOAD_ATTR" and isinstance(value, str):
            held = names.get(value)
            return isinstance(held, float) and not math.isfinite(held)
        return False
    if op == "LOAD_CONST":
        if isinstance(value, float):
            return not math.isfinite(value)
        if isinstance(value, str):
            return value.strip().lower().lstrip("+-") in _NONFINITE_WORDS
    return False


#: the names and texts that write an infinity or a nan
_NONFINITE_WORDS = ("inf", "infinity", "nan")


def _run_writing_nonfinite(call) -> "tuple[Any, bool]":
    """Intent:
        `call()`'s result, with whether the run executed an instruction
        that writes an infinity or a nan (`_writes_nonfinite`) in a body the exact
        reading compiled (a file of `_exact_body._READ_FILES`): the
        branch taken writes one, not merely the code somewhere.

    Raises:
        Whatever `call()` raises.

    Notes:
        Instructions are watched through `sys.monitoring` where Python
        has it (3.12 on), else through opcode tracing (`sys.settrace`).
        With every monitoring tool id taken, no write is seen.
    """
    import dis

    from . import _exact_body
    written = [False]
    marks: dict = {}

    def marked(code, names) -> set:
        if code not in marks:
            filename = code.co_filename
            marks[code] = set() if (
                filename not in _exact_body._READ_FILES
                or filename == _exact_body.__file__) else {
                    i.offset for i in dis.get_instructions(code)
                    if _writes_nonfinite(i, names)}
        return marks[code]

    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        def local(frame, event, arg):
            if event == "opcode" and frame.f_lasti in marks[frame.f_code]:
                written[0] = True
            return local

        def tracer(frame, event, arg):
            if not marked(frame.f_code, frame.f_globals):
                return None
            frame.f_trace_opcodes = True
            return local

        before = sys.gettrace()
        sys.settrace(tracer)
        try:
            out = call()
        finally:
            sys.settrace(before)
        return out, written[0]

    events = monitoring.events
    tool = None
    for candidate in range(6):
        try:
            monitoring.use_tool_id(candidate, "mathema.written_nonfinite")
        except ValueError:
            continue
        tool = candidate
        break
    if tool is None:
        return call(), False
    watched: list = []

    def started(code, offset):
        if marked(code, sys._getframe(1).f_globals):
            monitoring.set_local_events(tool, code, events.INSTRUCTION)
            watched.append(code)

    def stepped(code, offset):
        if offset in marks.get(code, ()):
            written[0] = True

    monitoring.register_callback(tool, events.PY_START, started)
    monitoring.register_callback(tool, events.INSTRUCTION, stepped)
    monitoring.set_events(tool, events.PY_START)
    try:
        out = call()
    finally:
        monitoring.set_events(tool, 0)
        for code in watched:
            monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, events.PY_START, None)
        monitoring.register_callback(tool, events.INSTRUCTION, None)
        monitoring.free_tool_id(tool)
    return out, written[0]


def _numpy_overflows(fn, args, kwargs) -> bool:
    """Intent:
        Whether the call `fn(*args, **kwargs)` overflows in numpy: run
        again with numpy's overflow error raised, it raises
        `FloatingPointError`. False without numpy, or when the call
        raises anything else.
    """
    np = sys.modules.get("numpy")
    if np is None:
        return False
    try:
        with np.errstate(over="raise", divide="ignore", invalid="ignore"):
            _exits.call(fn, *args, **kwargs)
    except FloatingPointError:
        return True
    except Exception:
        return False
    return False


def _constant_pair(bound, reach=None) -> "list | None":
    """Intent:
        The constant pair of a sequence whose elements range over
        `bound`: two equal elements, at 1.0 when the range holds it, else
        at the range's midpoint, else (a midpoint of zero) at half its
        upper end. None when the elements are not one real interval.
    """
    from .probing import _element_range
    span = _element_range(bound, reach)
    if span is None:
        return None
    lo, hi = span
    if lo <= 1.0 <= hi:
        value = 1.0
    else:
        value = lo / 2 + hi / 2
        if value == 0.0 and hi > 0:
            value = hi / 2
    return [value, value]


def _region_probe(fn, facts, cj, domain: dict, rng: random.Random,
                  trials: int, kind: str):
    """Intent:
        The empirical half shared by the two region families
        (`_REGION_SAFE`): `is_defined`, where a call inside the region
        must have a value (a finite return) and a call outside must
        not, and `is_overflow_safe`, where a call inside must not
        overflow and a call outside must. The bare claim (`is_defined(f)`,
        `is_overflow_safe(x)`) asks the inside condition at every
        sampled point of the domain. A stated region asks it at every
        sampled point inside and the outside condition at every
        sampled point outside. An indexed row (`is_defined[2]`) states
        one conjunct of the region, so it asks only the outside
        condition: inside, the other conjuncts decide. The first point
        that disagrees is the executed witness.

    Notes:
        Points come from the domain's corners, then points around the
        region's boundary (each link solved for one parameter under the
        fast wall-clock cap, the root offset a little each way), then
        seeded draws from the domain. The bare `is_overflow_safe` also
        tries the representation extremes the domain admits (the float
        corner, the exp threshold, the denormal band, or the claim's
        pseudo-infinity), since overflow lives there. An `is_defined`
        probe takes its corners from `_is_defined_reach` and treats a
        draw outside that reach, or outside the function's recorded
        `is_overflow_safe` region, as no trial. A point with
        a missing argument, or outside the domain, is not a trial.
        Returns the `(verdict, checked, counterexample, established,
        meta)` shape, with the counts inside and outside the region in
        `meta`, or None when a link is not a comparison.
    """
    import math as _math

    from .conjecture import _SAFE_FUNCS, MATH_CONSTANTS, _validate, call_defaults
    from .domain import domain_contains, is_missing
    from .gates import _fmt_point
    from .probing import _fmt_value
    words = _REGION_WORDS[kind]
    safe = _REGION_SAFE[kind]
    from ._missing_words import declared_optional_return
    declared_none = bool(declared_optional_return(fn))

    # a library function's defaulted parameters the claim leaves alone
    # are not passed (they take their defaults); a pinned one is
    # passed at its pin
    kept, call_pins, _problem = call_defaults(fn, cj)
    params = [p for p in facts.params if p not in kept]
    if not params:
        return None
    # a complex parameter no binding names ranges over the whole plane,
    # drawn and cornered as `for z in C` is
    domain = {**(domain or {}),
              **{p: "C" for p in params
                 if facts.param_kinds.get(p) == "complex"
                 and (domain or {}).get(p) is None}}
    bare = cj.relation == kind
    # an indexed row names one conjunct by number (`is_defined[2]`,
    # pinned `is_defined[2]@axis=1`); a row pinned to a call's
    # arguments (`is_defined@axis=1`) states the whole region
    import re as _re
    conjunct = not bare and bool(_re.search(
        r"\[\d+\]$", str(cj.name).split("@", 1)[0]))
    links = [] if bare else (list(cj.links)
                             or [(cj.lhs, cj.relation, cj.rhs)])
    compiled = []
    for lhs, rel, rhs in links:
        if rel not in _COMPARISONS or not rhs:
            return None
        try:
            code_l, _aux = _validate(lhs, set(params), frozenset())
            code_r, _aux = _validate(rhs, set(params), frozenset())
        except Exception:
            return None
        compiled.append((code_l, rel, code_r))
    # the claim's own premise: a point outside it is not a trial. The
    # running claim's premise guard decides when there is one; a claim
    # adjudicated without one (a pinned definedness premise) reads its
    # comparisons here
    from . import _premises
    from .conjecture import _parse_assuming_links, _split_top_and
    guard = _premises.current()
    premise = "" if guard is not None else (cj.assuming or "").strip()
    if premise.startswith("assuming"):
        premise = premise[len("assuming"):].strip()
    assumed = []
    for part in (_split_top_and(premise) if premise else ()):
        premise_links = _parse_assuming_links(part)
        if premise_links is None:
            return None
        for rel_parts in premise_links:
            if rel_parts.relation not in _COMPARISONS:
                return None
            try:
                assumed.append((
                    _validate(rel_parts.lhs, set(params), frozenset())[0],
                    rel_parts.relation,
                    _validate(rel_parts.rhs, set(params), frozenset())[0]))
            except Exception:
                return None
    compare = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
               "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
               ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}

    from ._restricted_eval import evaluate

    def satisfies(relations: list, point: dict) -> "bool | None":
        env = {**_SAFE_FUNCS, **MATH_CONSTANTS, **point}
        try:
            return all(bool(compare[rel](evaluate(cl, env), evaluate(cr, env)))
                       for cl, rel, cr in relations)
        except Exception:
            return None

    def inside(point: dict) -> "bool | None":
        return satisfies(compiled, point)

    shapes = _region_shapes(links, params, domain)
    # the parameters a `Vec`/`Mat` marker or the claim's space binding
    # (`R^n`, `[a, b]^(n,n)`) shapes, drawn at their declared axes with
    # shared dimension names sized alike
    from . import dimensions as _dimensions
    from .types import shapes_from_signature
    markers = shapes_from_signature(fn)
    marked = [p for p in params
              if p not in call_pins
              and (getattr(markers.get(p), "dims", ())
                   or getattr((domain or {}).get(p), "dims", ()))]
    resolver = None
    if marked:
        try:
            resolver = _dimensions.resolve(facts, markers,
                                           claim_domain=domain)
        except _dimensions.DimensionConflict:
            resolver = _dimensions.resolve(facts, markers)
    # only a real number has a magnitude reach and corners
    from .probing import _bound_is_complex as _complex_bound
    numeric = [p for p in params
               if p not in marked
               and facts.param_kinds.get(p) not in (*SEQUENCE_KINDS, "table",
                                                    "dict")
               and (facts.param_kinds.get(p, "unknown")
                    in _WITNESS_SCALAR_KINDS
                    or _interval_ends((domain or {}).get(p)) is not None
                    or _complex_bound((domain or {}).get(p)))]
    unreached = {p: "array" for p in params if p not in numeric}
    reach, reach_note = ({}, None)
    overflow_safe: list = []
    overflow_texts: list = []
    if kind == "is_defined":
        links_o, overflow_texts, owner = _overflow_safe_rows(fn, cj)
        reach, reach_note = _is_defined_reach(fn, cj, params, domain,
                                              {**unreached, **shapes},
                                              links_o, overflow_texts,
                                              owner)
        overflow_safe = _compiled_links(links_o, params)

    # the parameters held at their `None` default: absent, not missing
    held = _held_at_none(fn, facts, domain)

    def admitted(point: dict) -> bool:
        if overflow_safe and satisfies(overflow_safe, point) is False:
            return False
        for p, v in point.items():
            if is_missing(v) and not (p in held and v is None):
                return False
            if kind == "is_overflow_safe" and isinstance(v, float) \
                    and _math.isinf(v):
                # overflow is an infinity from finite inputs; an
                # infinite input is not a trial
                return False
            bound = (domain or {}).get(p)
            span = reach.get(p)
            if span is not None and isinstance(v, (int, float)) \
                    and not span[0] <= v <= span[1]:
                return False
            if bound is None:
                continue
            dims = getattr(bound, "dims", None)
            if dims:
                # a space binding (`R^n`, `R^(n,n)`): a non-empty array
                # with that many axes
                if not _has_axes(v, len(dims)):
                    return False
                continue
            try:
                if not domain_contains(v, bound):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    # the form each unshaped array parameter is drawn in: a table as a
    # dict of equal-length columns (realised into its runtime type by
    # the caller), a list of lists where the parameter's type is a
    # matrix, else a sequence in the container its annotation names
    from .conjecture import _table_columns
    array_forms: dict = {}
    for p in params:
        if p in marked or p in call_pins or p in shapes:
            continue
        p_kind = facts.param_kinds.get(p, "unknown")
        detected = (getattr(facts, "runtime_types", None) or {}).get(p) or ()
        if p_kind == "table":
            array_forms[p] = "table"
        elif p_kind == "mat" or (p_kind in SEQUENCE_KINDS and detected
                                 and detected[0].kind == "mat"):
            array_forms[p] = "mat"
        elif p_kind in SEQUENCE_KINDS:
            array_forms[p] = "vec"
    columns = {p: _table_columns(p, cj, facts)
               for p, form in array_forms.items() if form == "table"}
    containers = {p: _annotated_container(fn, p) for p in array_forms}

    def as_container(p: str, value):
        return _as_annotated(value, containers.get(p))

    def draw_one(p: str):
        from .matrices import _rand
        if p in call_pins:
            return call_pins[p]
        if p in held:
            return None
        if shapes.get(p) == "matrix":
            return _rand(rng.randint(2, 5), rng)
        if shapes.get(p) == "sequence":
            element = (_typed_element_draw(fn, p, domain, rng)
                       or (lambda: rng.uniform(-10.0, 10.0)))
            return [element() for _ in range(rng.randint(1, 6))]
        form = array_forms.get(p)
        if form == "table":
            n = rng.randint(1, 6)
            return {c: _synth("sequence", rng, None, length=n)
                    for c in columns[p]}
        if form == "mat":
            rows, cols = rng.randint(1, 5), rng.randint(1, 5)
            return [[rng.uniform(-10.0, 10.0) for _ in range(cols)]
                    for _ in range(rows)]
        kind = facts.param_kinds.get(p, "unknown")
        bound = (domain or {}).get(p)
        if kind in SEQUENCE_KINDS:
            from .probing import typed_element_bound
            bound = typed_element_bound(fn, p, bound)
        value = _synth(kind, rng, bound)
        return as_container(p, value) if form == "vec" else value

    def draw_marked(sizes: dict, p: str):
        bound = (domain or {}).get(p)
        typed = _typed_element_draw(fn, p, domain, rng)
        if typed is not None:
            return resolver.synth(p, sizes, typed, rng)
        if getattr(bound, "pieces", None):
            # a declared element bound (`[a, b]^n`) holds every element
            return resolver.synth(p, sizes,
                                  lambda: _synth("float", rng, bound), rng)
        return resolver.synth(p, sizes, lambda: rng.uniform(-10.0, 10.0),
                              rng)

    def draw(corner: "tuple | None" = None,
             boundary: "tuple | None" = None) -> dict:
        # `corner`, `(param, pair)`: that array parameter holds the
        # pair's two values in turn, element after element, with at
        # least two elements along each axis its shape leaves free.
        # `boundary`, `(param, shape)`: that marked parameter sits on
        # its shape region's edge, sized by the trial's dimensions, so
        # a name it shares sizes every parameter alike: a singular
        # square matrix, its axes one dimension of at least two, or
        # the empty vector, its dimension at zero for every parameter
        # that dimension sizes
        lo = ({resolver.key(corner[0], a): 2
               for a in range(resolver.shapes[corner[0]].ndim)}
              if corner is not None and corner[0] in marked else {})
        edge_keys = ([resolver.key(boundary[0], a)
                      for a in range(resolver.shapes[boundary[0]].ndim)]
                     if boundary is not None else [])
        if boundary is not None and boundary[1] == "matrix":
            lo = {**lo, **{k: 2 for k in edge_keys}}
        sizes = (resolver.draw_sizes(
            rng, lo=lo, hi={k: 5 for k in resolver.distinct_keys()})
            if resolver is not None else {})
        if edge_keys and boundary[1] == "matrix":
            for k in edge_keys[1:]:
                sizes[k] = sizes[edge_keys[0]]
        elif edge_keys:
            sizes[edge_keys[0]] = 0
        point = {p: draw_marked(sizes, p) if p in marked else draw_one(p)
                 for p in params}
        if corner is not None:
            point[corner[0]] = corner_array(corner[0], corner[1], sizes)
        if edge_keys and boundary[1] == "matrix":
            from .matrices import _synth_singular
            point[boundary[0]] = _synth_singular(sizes[edge_keys[0]], rng)
        held = (*call_pins, boundary[0]) if boundary is not None else tuple(call_pins)
        placed = _placed(point, rng, keep=held)
        return point if placed is None else placed

    def corner_array(p: str, pair: list, sizes: dict):
        import itertools
        if p in marked:
            cycle = itertools.cycle(pair)
            return resolver.synth(p, sizes, lambda: next(cycle), rng)
        line = [pair[i % 2] for i in range(3)]
        form = array_forms[p]
        if form == "table":
            return {c: list(line) for c in columns[p]}
        if form == "mat":
            return [[pair[(i + j) % 2] for j in range(2)] for i in range(2)]
        return as_container(p, line)

    def array_corners():
        # every array parameter meets the magnitude corners of its
        # element range (`probing.sequence_corners`): the pairs that
        # cancel at a large magnitude and the same-sign pair at each
        # end past half the representation's reach, the other
        # parameters drawn as usual
        from .probing import sequence_corners
        from .records import operational_range
        pinf = operational_range(cj)
        for p in params:
            if p not in marked and p not in array_forms:
                continue
            bound = (domain or {}).get(p)
            if pinf is not None and not getattr(bound, "pieces", None) \
                    and _interval_ends(bound) is None:
                bound = tuple(pinf)
            if _typed_element_draw(fn, p, domain, rng) is not None:
                # elements of another type than the reals have no
                # magnitude corners of a real range
                continue
            for pair in sequence_corners(
                    bound, distinct=containers.get(p) in (set, frozenset)):
                yield draw((p, pair))
            if containers.get(p) not in (set, frozenset):
                flat = _constant_pair(bound, pinf)
                if flat is not None:
                    # two equal elements: a spread of zero
                    yield draw((p, flat))

    def shape_boundaries():
        # the edge of a shape region: a singular matrix sits on
        # `det(a) != 0`'s boundary, the empty sequence below `dim(a) >= 1`;
        # a parameter whose axes the dimension plan sizes meets it at
        # the trial's sizes, so a dimension it shares by name stays
        # shared (`draw`'s `boundary`)
        from .matrices import _synth_singular
        for p, shape in sorted(shapes.items()):
            for _ in range(3):
                if p in marked and resolver is not None \
                        and p in resolver.shapes \
                        and resolver.shapes[p].ndim == (2 if shape == "matrix" else 1):
                    yield draw(boundary=(p, shape))
                    continue
                yield {**draw(), p: (_synth_singular(rng.randint(2, 5), rng)
                                     if shape == "matrix" else [])}

    def corners():
        from .probing import _bound_is_complex
        from .representations import PY_COMPLEX128
        for p in params:
            if p in call_pins or p in marked:
                continue
            if _bound_is_complex((domain or {}).get(p)):
                # the plane's far points on both axes, at the reach
                span = reach.get(p)
                r = (max(abs(span[0]), abs(span[1])) if span is not None
                     else float(PY_COMPLEX128.max_magnitude or 0.0))
                for v in (complex(-r, 0.0), complex(r, 0.0),
                          complex(0.0, -r), complex(0.0, r)):
                    yield {**draw(), p: v}
                continue
            if p not in numeric:
                continue
            ends = reach.get(p) or _interval_ends((domain or {}).get(p))
            if ends is None:
                continue
            lo, hi = ends
            mid = (lo + hi) / 2
            if facts.param_kinds.get(p) == "int":
                # an integer parameter's corners are the whole numbers
                # at and between its ends
                lo, hi, mid = math.ceil(lo), math.floor(hi), math.floor(mid)
            for v in (lo, hi, mid):
                yield {**draw(), p: v}

    def extremes():
        # the bare overflow claim: the representation extremes each
        # scalar parameter's bound admits, where overflow lives
        from .hazards import _extreme_candidates
        from .records import operational_range
        pinf = operational_range(cj)
        for p in params:
            if p in call_pins or shapes.get(p) is not None \
                    or p not in numeric:
                continue
            for v in _extreme_candidates((domain or {}).get(p),
                                         pseudo_infinity=pinf):
                yield {**draw(), p: v}

    def near_boundaries():
        import sympy as _sympy

        from ._timeout import FAST_TIMEOUT_SECONDS as _FAST
        from ._timeout import _with_timeout as _capped
        from .grammar import _node_to_sympy
        import ast as _ast
        for lhs, _rel, rhs in links:
            try:
                gap = (_node_to_sympy(_ast.parse(lhs, mode="eval").body)
                       - _node_to_sympy(_ast.parse(rhs, mode="eval").body))
            except Exception:
                continue
            by_name = {str(sym): sym for sym in gap.free_symbols}
            for p in params:
                if p not in by_name:
                    continue
                base = draw()
                held = gap.subs({by_name[q]: base[q] for q in params
                                 if q != p and q in by_name
                                 and isinstance(base[q], (int, float))})
                try:
                    roots = _capped(lambda: _sympy.solve(held, by_name[p]),
                                    _FAST)
                except TimeoutError:
                    return
                except Exception:
                    continue
                for root in roots:
                    if root.free_symbols or not root.is_real:
                        continue
                    for off in _WITNESS_OFFSETS + (1e-6, -1e-6, 10.0, -10.0):
                        yield {**base, p: float(root) + off}

    def emptied():
        # the inputs a subscript, a field read or a conversion fails
        # on: the empty sequence, string and mapping, text that is no
        # number, and a mapping without each key the body reads
        from .probing import _synth_dict
        from .symbolic._base import _dict_key_tree
        for p in params:
            if p in call_pins or p in held or p in marked or p in shapes:
                continue
            p_kind = facts.param_kinds.get(p)
            if array_forms.get(p) == "mat":
                # a matrix keeps at least one row: the row is empty
                yield {**draw(), p: [[]]}
            elif p_kind in SEQUENCE_KINDS:
                yield {**draw(), p: as_container(p, [])}
            elif p_kind == "string":
                # the empty string, and text no number conversion parses
                yield {**draw(), p: ""}
                yield {**draw(), p: "x"}
            elif p_kind == "dict":
                yield {**draw(), p: {}}
                keys = (_dict_key_tree(facts.tree, p)
                        if facts.tree is not None else {})
                for key in keys:
                    without = _synth_dict(keys, rng)
                    without.pop(key, None)
                    yield {**draw(), p: without}

    def candidates():
        yield from corners()
        yield from array_corners()
        if kind == "is_defined":
            yield from emptied()
        if bare and kind == "is_overflow_safe":
            yield from extremes()
        if not bare:
            yield from shape_boundaries()
            yield from near_boundaries()
        for _ in range(trials):
            yield draw()

    from .conjecture import deliberate_raise, guard_cut_texts
    # the plane a complex parameter no binding names is drawn over is
    # not a binding
    reads_working = _is_defined_working(fn, facts, set(cj.domain or {}) | {
        p for p in _claim_bound(fn, domain)
        if not (domain.get(p) == "C" and (cj.domain or {}).get(p) is None
                and facts.param_kinds.get(p) == "complex")}, domain)
    checked = n_in = n_out = cut = 0
    # the draws where f's computation overflowed, and the first of them:
    # is_computation_safe's fact, no trial of definedness
    overflows, overflow_at = 0, None
    # the draws whose infinity or nan nothing tells from an overflow
    undecidable, undecidable_at = 0, None
    seen: set = set()
    for point in candidates():
        key = tuple(repr(point[p]) for p in params)
        if key in seen or not admitted(point) \
                or (assumed and not satisfies(assumed, point)) \
                or (guard is not None and not guard.admits_point(point)):
            continue
        seen.add(key)
        where = True if bare else inside(point)
        if where is None:
            continue
        try:
            call_args, call_kwargs = call_arguments(fn, params, point)
            with _pinned_float_env():
                out = _exits.call(fn, *call_args, **call_kwargs)
        except _premises.PremiseRejected:
            continue
        except Exception as exc:
            if kind == "is_defined" and bare and reads_working \
                    and deliberate_raise(exc, fn):
                # the function's own guard rejects the call: outside its
                # working domain (decision A), no trial
                cut += 1
                continue
            out, raised = None, exc
            what = f"raised {exception_name(exc)}"
        else:
            raised = None
            what = f"returned {_fmt_value(out)}"
        ok = safe(out, raised)
        cause = (_nonfinite_cause(fn, out, raised, call_args, call_kwargs)
                 if kind == "is_defined" and not ok
                 and (raised is None or not _no_overflow(None, raised))
                 and (raised is not None or _holds_infinity_or_nan(out))
                 else "no value")
        if cause == "overflow":
            # 2x has a value at every real x where its float run
            # overflows: the computation's fact, not a missing value
            overflows += 1
            if overflow_at is None:
                overflow_at = (_fmt_point(point, params), what)
            continue
        if cause is None:
            # an infinity or a nan nothing tells from an overflow: the
            # point decides nothing either way
            undecidable += 1
            if undecidable_at is None:
                undecidable_at = (_fmt_point(point, params), what)
            continue
        checked += 1
        n_in, n_out = n_in + bool(where), n_out + (not where)
        if kind == "is_defined" and raised is None and out is None and not declared_none:
            # None under a return type that does not admit it is no value
            ok, what = False, "returned None, which its return type does not admit"
        if ok == where or (conjunct and where):
            continue
        at = _fmt_point(point, params)
        pole = (kind == "is_overflow_safe" and raised is None
                and _divides_by_zero(fn, call_args, call_kwargs))
        if pole:
            cx = (f"{at}: f {what} at a pole (numpy reports a division by "
                  f"zero), not an overflow; the computation has no finite "
                  f"value there")
        elif bare:
            cx = f"{at}: f {what}, {words['bare']}"
        elif where:
            cx = f"{at}: inside the stated region, f {what}"
        else:
            cx = f"{at}: f {what}, {words['outside']}"
        found = {"mathema.witness_executed": True}
        return ("falsified", checked, cx, None, found)
    overflow_words = None
    if overflows:
        at, what = overflow_at
        overflow_words = (
            f"the computation overflowed at {overflows} drawn point"
            f"{'s' if overflows != 1 else ''}, first at {at} (f {what}), "
            f"where the inputs are finite: a finding for "
            f"is_computation_safe (is_overflow_safe), not a point where f "
            f"has no value, so not a trial of is_defined")
    if undecidable:
        at, what = undecidable_at
        why = (f"f {what} at {at}{f' and at {undecidable - 1} more drawn point' if undecidable > 1 else ''}"
               f"{'s' if undecidable > 2 else ''}, a value that cannot be told "
               f"from an overflow of the computation or a point where f has "
               f"no value, which an exact reading of the body and the "
               f"functions it calls, an overflow error, or numpy's overflow "
               f"flag would decide, so the claim is not decided there")
        if overflow_words:
            why = f"{why}, while {overflow_words}"
        return "unknown", checked, why
    if checked == 0:
        if overflow_words:
            return ("skipped", 0, overflow_words, None,
                    {"mathema.sampled": overflow_words})
        return "skipped", 0, None
    sampled = (words["sampled_bare"] if bare else
               words["sampled_conjunct"] if conjunct else
               words["sampled"]).format(checked=checked, n_in=n_in,
                                        n_out=n_out)
    if reach_note:
        sampled = f"{sampled}; {reach_note}"
    if overflow_words:
        sampled = f"{sampled}; {overflow_words}"
    if cut:
        cuts = guard_cut_texts(fn, facts)
        sampled = (f"{sampled}; {cut} drawn points lie where f's own guard "
                   f"rejects the call"
                   + (f" ({' or '.join(cuts)})" if cuts else "")
                   + ", outside its working domain")
    return "holds", checked, None, None, {"mathema.sampled": sampled}


def _is_defined_probe(fn, facts, cj, domain: dict, rng: random.Random,
                      trials: int):
    """Empirical half of `is_defined`, for any target whose region
    equivalence (the derive half) declines or does not decide: the
    `_region_probe` with "has a value" (a finite return) as the inside
    condition. The bare `is_defined(f)` is also the parent of
    is_language_defined and is_numerically_defined: falsified where one
    of them is, and no stronger than the weakest of them."""
    own = _region_probe(fn, facts, cj, domain, rng, trials, "is_defined")
    if cj.relation != "is_defined" or own is None:
        return own
    verdict, checked, cx, established, meta = split_probe_result(own)
    if verdict == "falsified":
        return own
    from ._premises import unguarded
    rolled = _roll_up(unguarded(fn), facts,
                      _tree_children(unguarded(fn), facts, cj, domain,
                                     _DEFINED_CHILDREN), trials)
    if rolled is None:
        return own
    c_verdict, c_checked, c_cx, _c_est, c_meta = rolled
    meta = {**(meta or {}),
            "mathema.children": c_meta["mathema.children"]}
    if c_verdict == "falsified":
        if c_meta.get("mathema.cause"):
            meta["mathema.cause"] = c_meta["mathema.cause"]
        return "falsified", checked + c_checked, c_cx, None, meta
    order = ("unknown", "skipped", "holds", "proven")
    weakest = min((verdict, c_verdict), key=order.index)
    if weakest == "proven":
        return verdict, checked, cx, established, meta
    if weakest == "skipped":
        weakest = verdict
    return weakest, checked, cx, None, meta


def _has_axes(value, axes: int) -> bool:
    """Whether `value` is a non-empty nested list or tuple (or array)
    `axes` levels deep, with real numbers at the bottom."""
    if axes == 0:
        return (isinstance(value, (int, float))
                and not isinstance(value, bool)) or (
            hasattr(value, "dtype") and getattr(value, "shape", None) == ())
    if hasattr(value, "tolist") and hasattr(value, "shape"):
        value = value.tolist()
    return (isinstance(value, (list, tuple)) and len(value) >= 1
            and all(_has_axes(v, axes - 1) for v in value))


def _region_shapes(links: list, params: list, domain: dict) -> dict:
    """Intent:
        The parameters an `is_defined` region reads as arrays, mapped to
        `"matrix"` or `"sequence"`: a parameter bound over `R^(n,n)` or
        read through `det(...)` is a square matrix, one bound over `R^n`
        or read through `dim(...)` is a sequence.
    """
    import re
    out: dict = {}
    text = " ".join(f"{lhs} {rhs}" for lhs, _rel, rhs in links)
    for p in params:
        dims = getattr((domain or {}).get(p), "dims", None) or ()
        if len(dims) == 2 or re.search(rf"\bdet\s*\(\s*{p}\s*\)", text):
            out[p] = "matrix"
        elif len(dims) == 1 or re.search(rf"\bdim\s*\(\s*{p}\b", text):
            out[p] = "sequence"
    return out


def _matrix_property(name: str):
    from .matrices import PROPERTIES
    return PROPERTIES.get(name)


def _synth_matrix(n: int, rng: random.Random) -> list:
    return [[rng.uniform(-5, 5) for _ in range(n)] for _ in range(n)]


def _non_finite_matrix(n: int, rng: random.Random) -> list:
    """A random n-by-n matrix with one entry a NaN or an infinity."""
    m = _synth_matrix(n, rng)
    m[rng.randrange(n)][rng.randrange(n)] = rng.choice(
        (float("nan"), float("inf"), float("-inf")))
    return m


def _violating_matrix(prop, n: int, rng: random.Random,
                      tries: int = 20) -> "list | None":
    """A random n-by-n matrix that does NOT have `prop`, for the guard
    check; None when none turned up (a property almost every random
    matrix satisfies, so the guard question is not meaningful). A
    finiteness guard is tried against a matrix holding a NaN or an
    infinity."""
    if prop.name == "is_finite":
        return _non_finite_matrix(n, rng)
    for _ in range(tries):
        m = _synth_matrix(n, rng)
        if prop.check(m) is False:
            return m
    return None


def _premise_structures(cj) -> dict:
    """The structure premises of a claim's `assuming` clause,
    `{param: (prop, ...)}` entailment-closed (`assuming A is
    symmetric` gives `{"A": ("is_symmetric",)}`)."""
    import re

    from .conjecture import _split_top_and
    from .grammar import parse_domain_safety
    from .matrices import PROPERTIES, entailed
    text = re.sub(r"^\s*assuming\s+", "", (cj.assuming or "").strip())
    found: dict = {}
    for part in _split_top_and(text) if text else ():
        parsed = parse_domain_safety(part.strip())
        if (parsed is not None and not parsed[0].startswith("not ")
                and parsed[0] in PROPERTIES and parsed[1].isidentifier()):
            found.setdefault(parsed[1], set()).add(parsed[0])
    return {p: tuple(sorted(entailed(props))) for p, props in found.items()}


def _structured_draws(fn, facts, cj, domain: dict):
    """Intent:
        A per-trial drawer of every parameter for a matrix property
        claim: a matrix sized by its `Shape` marker or `R^(m,n)` domain
        (shared dimension names share one size, a fixed size stays
        fixed) and synthesised with its structure markers and
        structure premises; a vector sized the same way; a number
        from its domain, an integer, flag, string or mapping as its own
        kind. A parameter with no shape and no domain is a square matrix
        of a random size, as before any shape was known, and one
        `_held_at_none` holds is None.
    """
    from . import dimensions
    from .matrices import synth_for
    from .types import shapes_from_signature, structures_from_signature
    shapes = shapes_from_signature(fn)
    structures = dict(structures_from_signature(fn))
    for p, props in _premise_structures(cj).items():
        structures[p] = tuple(sorted(set(structures.get(p, ())) | set(props)))
    try:
        resolver = dimensions.resolve(facts, shapes, claim_domain=domain)
    except dimensions.DimensionConflict:
        resolver = dimensions.resolve(facts, shapes)

    from .matrices import rank_edge
    drawn = [0]
    held = _held_at_none(fn, facts, domain)

    def draw(rng: random.Random) -> list:
        drawn[0] += 1
        sizes = resolver.draw_sizes(rng, hi={k: 5 for k in
                                             resolver.distinct_keys()})
        out: list = []
        for p in facts.params:
            if p in held:
                out.append(None)
                continue
            shape = resolver.shapes.get(p)
            declared = p in shapes or getattr((domain or {}).get(p),
                                              "dims", ())
            ndim = shape.ndim if shape is not None and declared else 0
            props = structures.get(p, ())
            kind = facts.param_kinds.get(p, "scalar")
            typed = (_typed_element_draw(fn, p, domain, rng)
                     if kind in SEQUENCE_KINDS else None)
            if typed is not None and ndim < 2 and not props:
                # a sequence whose annotation states its element type: a
                # vector of elements of that type
                n = (sizes.get(resolver.key(p, 0)) if ndim == 1 else None) \
                    or rng.randint(1, 5)
                out.append([typed() for _ in range(n)])
                continue
            if ndim == 2 or (ndim == 0 and (props or kind in SEQUENCE_KINDS)):
                if ndim == 2:
                    rows = sizes.get(resolver.key(p, 0)) or 3
                    cols = sizes.get(resolver.key(p, 1)) or 3
                else:
                    rows = cols = rng.randint(1, 5)
                if props and rows == cols:
                    out.append(synth_for(props, rows, rng))
                else:
                    out.append(rank_edge(
                        [[rng.uniform(-5, 5) for _ in range(cols)]
                         for _ in range(rows)], drawn[0] - 1))
            elif ndim == 1:
                n = sizes.get(resolver.key(p, 0)) or 3
                bound = (domain or {}).get(p)
                if getattr(bound, "pieces", None):
                    # a declared element bound (`[a, b]^n`) holds every
                    # element of the draw
                    out.append([_synth("float", rng, bound)
                                for _ in range(n)])
                else:
                    out.append([rng.uniform(-5, 5) for _ in range(n)])
            else:
                # a number, a flag, a string or a mapping drawn as its
                # own kind; any other kind as a real number
                own = kind if kind in _OWN_KIND_DRAWS else "float"
                out.append(_synth(own, rng, (domain or {}).get(p)))
        return out
    return draw


#: the parameter kinds a matrix property claim draws as themselves
_OWN_KIND_DRAWS = frozenset({"int", "bool", "string", "complex", "dict"})


def _executed_meta(executed: bool) -> tuple:
    """Intent:
        The trailing meta a probe's falsification carries: a mapping
        holding `mathema.witness_executed` inside a check
        (`families._checking`) when the run at its witness executed
        what the claim names, else nothing.
    """
    return (({"mathema.witness_executed": True},)
            if executed and _families._IN_CHECK.get() else ())


def _matrix_output_probe(prop):
    """The output/expression check: per trial synthesize every
    parameter (with its shape, structure markers and structure
    premises) and place it on the claim's equality premises, keep
    only points inside every premise, evaluate the predicate's
    argument expression (which calls `f` and may combine matrices) in
    the claim namespace every probe shares, and test the resulting
    value for the property. A raise from `f` at such a point is no
    value and falsifies, the exception named; a raise from the
    expression around it is a broken sample. A falsification carries
    `mathema.witness_executed` (`_executed_meta`) when its witness came
    from a call of `f`, or from the expression evaluated whole when it
    names no `f`. Holds when every
    evaluable value has the property, falsifies with the witnessing
    arguments when one does not, skips when the property could not be
    decided on any value (a spectral check with no numpy, or no point
    inside the premises). A result that is not a number, nor a vector
    or matrix of numbers, leaves `is_finite` and `is_real` undecided:
    unless another point falsifies, the probe answers unknown with the
    first such point and `matrices.NOT_A_NUMBER`. A complex result
    leaves a structural property (every one but `is_finite` and
    `is_real`) undecided the same way, with the reason."""
    def probe(fn, facts, cj, domain, rng, trials):
        import ast as _ast

        from .domain import is_missing
        from ._premises import PremiseRejected
        from ._exact_side import alias_f_calls
        try:
            code = alias_f_calls(_ast.parse(cj.lhs, mode="eval"), facts.params)
            compile(code, "<claim>", "eval")
        except SyntaxError:
            return None
        from .matrices import NOT_A_NUMBER, holds_complex, is_numeric
        draw = _structured_draws(fn, facts, cj, domain)
        held = _held_at_none(fn, facts, domain)
        # the arguments a witness names: the ones the claim's expression
        # reads, the rest taking f's defaults
        read = {n.id for n in _ast.walk(_ast.parse(cj.lhs, mode="eval"))
                if isinstance(n, _ast.Name)}
        shown = tuple(p for p in facts.params if p in read) or tuple(facts.params)
        names_f = any(isinstance(n, _ast.Call) and isinstance(n.func, _ast.Name)
                      and n.func.id == "f"
                      for n in _ast.walk(_ast.parse(cj.lhs, mode="eval")))
        checked = 0
        not_a_number = None
        complex_matrix = None
        for _ in range(trials):
            point = _placed(dict(zip(facts.params, draw(rng))), rng)
            if point is None or not _admitted(point):
                continue
            witness = _fmt(tuple(point[p] for p in shown), shown)
            raised: list = []
            calls: list = []
            try:
                value = _eval_matrix_expr(code, point, fn, raised=raised,
                                          calls=calls)
            except PremiseRejected:
                continue
            except Exception:
                # a raise at a missing input is classified, not judged
                if raised and not any(is_missing(v) for p, v in point.items()
                                      if not (p in held and v is None)):
                    checked += 1
                    return ("falsified", checked,
                            f"{witness}: f raised "
                            f"{exception_name(raised[0])}, no value",
                            None) + _executed_meta(True)
                continue
            if prop.level != "finite" and holds_complex(value):
                # the structural families read real matrices only
                if complex_matrix is None:
                    complex_matrix = (f"{witness}: the result is a complex "
                                      f"matrix, and {prop.name} is read over "
                                      f"real matrices only in this release")
                continue
            got = prop.check(value)
            if got is None:
                if prop.level == "finite" and not_a_number is None \
                        and not is_numeric(value):
                    not_a_number = f"{witness}: {NOT_A_NUMBER}"
                continue
            checked += 1
            if got is not True:
                return ("falsified", checked,
                        f"{witness}: result is not "
                        f"{prop.name[3:]}",
                        None) + _executed_meta(bool(calls) or not names_f)
        if not_a_number is not None:
            return ("unknown", checked, not_a_number, None)
        if complex_matrix is not None:
            return ("unknown", checked, complex_matrix, None)
        if checked == 0:
            return ("skipped", 0, None, None)
        return ("holds", checked, None, None)
    return probe


def _matrix_guard_probe(prop):
    """The precondition/guard check for a bare-parameter predicate
    (`is_symmetric(A)`): does the function REJECT an argument that
    lacks the property, the value-analogue of excluded_outside_domain.
    Holds when a synthesized violating input raises or returns None;
    falsifies with that input when the function silently accepts it."""
    def probe(fn, facts, cj, domain, rng, trials):
        from ._premises import PremiseRejected
        target = cj.lhs.strip()
        if target not in facts.params:
            return None
        checked = 0
        for _ in range(trials):
            bad = _violating_matrix(prop, rng.randint(2, 5), rng)
            if bad is None:
                continue
            checked += 1
            args = _synth_other_params(fn, facts, target, domain, rng)
            try:
                out = _call_with_target(fn, facts, target, args, bad)
            except PremiseRejected:
                checked -= 1  # outside the claim's premises, not a trial
                continue
            except Exception:
                continue     # rejected: the guard fired
            if out is None:
                continue     # a graceful decline is a guard too
            return ("falsified", checked,
                    f"{prop.name[3:]} not enforced: accepted "
                    f"{_fmt((bad,), (target,))}", None)
        if checked == 0:
            return ("skipped", 0, None, None)
        return ("holds", checked, None, None)
    return probe


def _eval_matrix_expr(code, env: dict, fn, raised: "list | None" = None,
                      calls: "list | None" = None):
    """Evaluate a claim expression (its tree) over drawn values in the
    one namespace every probe of a claim shares
    (`_linalg_eval.FUNCTIONS`): vectors and matrices are numpy arrays,
    `f(...)` calls the real function with its own runtime types, and
    the value comes back as plain lists, the form the matrix property
    checks read. Each exception `f` itself raises is appended to
    `raised` when given, and each call of `f` to `calls`."""
    from . import _linalg_eval as lae
    call = lae.law_callable(fn)
    if raised is not None or calls is not None:
        inner = call

        def call(*args, **kwargs):
            if calls is not None:
                calls.append(args)
            try:
                return inner(*args, **kwargs)
            except Exception as exc:
                if raised is not None:
                    raised.append(exc)
                raise
    from ._exact_side import F_CALL
    # a parameter named f in `env` takes the name f; the call reaches
    # the function as F_CALL then
    names = {"f": call, F_CALL: call, **lae.FUNCTIONS,
             **{k: lae.as_array(v) for k, v in env.items()}}
    from ._restricted_eval import evaluate
    with _pinned_float_env():
        value = evaluate(code, names)
    return lae.to_plain(value)


class MatrixPropertyFamily:
    """The claim family for every matrix structure predicate. One
    class, driven by the property registry: `is_symmetric(f(A))`
    checks the output, `is_symmetric(A)` checks that the function
    guards the precondition. The examine route runs the empirical
    check (a symbolic derive half lands with the MatrixSymbol
    backend)."""

    def can_handle(self, fn, facts, claim_name: str) -> bool:
        base = claim_name.split("[", 1)[0]
        return _matrix_property(base) is not None

    def routes(self) -> dict:
        return {"probe:algorithmic": self._probe}

    def _probe(self, fn, facts, cj, domain, rng, trials):
        prop = _matrix_property(cj.relation)
        if prop is None:
            return None
        bare = cj.lhs.strip() in facts.params
        inner = (_runs_the_function(_matrix_guard_probe(prop)) if bare
                 else _matrix_output_probe(prop))
        return inner(fn, facts, cj, domain, rng, trials)


def _check_sorted_output(out):
    """True when `out` is a sorted sequence, False when out of order,
    None when it is not a sequence or its elements do not order."""
    try:
        seq = list(out)
    except TypeError:
        return None
    try:
        return seq == sorted(seq)
    except TypeError:
        return None


def _check_output_never_none(out):
    """True unless the output is None."""
    return out is not None


_OUTPUT_CHECKS = {
    "is_sorted_output": _check_sorted_output,
    "output_never_none": _check_output_never_none,
}


def _output_predicate_probe(check):
    """A probe over a function's OUTPUT value: per trial synthesize every
    argument by its kind (on the claim's equality premises), one
    `_held_at_none` holds at None, call f, and
    test the returned value with `check` (True has the property, False
    does not with a witness, None undecided this round). A raise at a
    point without a missing argument is no output and falsifies."""
    def probe(fn, facts, cj, domain, rng, trials):
        from .domain import is_missing
        held = _held_at_none(fn, facts, domain)

        def trial(_args):
            point = _placed({p: None if p in held else
                             _synth(facts.param_kinds.get(p, "scalar"),
                                    rng, (domain or {}).get(p))
                             for p in facts.params}, rng)
            if point is None:
                return None
            filled = [point[p] for p in facts.params]
            try:
                with _pinned_float_env():
                    out = _exits.call(fn, *filled)
            except Exception as exc:
                if any(is_missing(v) for p, v in point.items()
                       if not (p in held and v is None)):
                    # a raise at a missing input is classified, not judged
                    return None
                return (f"{_fmt(tuple(filled), tuple(facts.params))}: f raised "
                        f"{exception_name(exc)}, no output")
            got = check(out)
            if got is None:
                return None
            if got is True:
                return True
            return f"{_fmt(tuple(filled), tuple(facts.params))}: output {out!r} fails {cj.relation}"
        target = facts.params[0] if facts.params else ""
        return _probe_trials(fn, facts, target, domain, rng, trials, trial)
    return probe


class OutputPredicateFamily:
    """One output-contract predicate over a function's OUTPUT value
    (`is_sorted_output(f(xs))`, `output_never_none(f(x))`): sample the
    arguments, call f, test the returned value. Empirical only, the
    property is of the runtime value, not of the code, so there is no
    derive half."""

    def __init__(self, name: str, check):
        self._name = name
        self._probe = _output_predicate_probe(check)

    def can_handle(self, fn, facts, claim_name: str) -> bool:
        return claim_name.split("[", 1)[0] == self._name

    def routes(self) -> dict:
        return {"probe:algorithmic": _runs_the_function(self._probe)}


def _is_library_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                               relation: str, domain: dict | None = None,
                               tolerance: float | None = None):
    """Structural half of is_library_safe: decline. Whether a covered
    library call ever reaches its nan region over the declared domain is
    established empirically by the probe (which samples the domain and
    the boundary specials), not proved symbolically here."""
    return None


def _raised_by_library(exc: BaseException, library: str) -> bool:
    """Intent:
        Whether an exception is the library failing rather than the
        caller refusing an input: a floating-point error, or a raise
        whose traceback passes through a file of the library's own
        package.
    """
    import importlib
    import os
    if isinstance(exc, FloatingPointError):
        return True
    try:
        pkg = os.path.dirname(os.path.realpath(
            importlib.import_module(library).__file__ or ""))
    except Exception:
        return False
    if not pkg:
        return False
    tb = exc.__traceback__
    while tb is not None:
        path = os.path.realpath(tb.tb_frame.f_code.co_filename)
        if path.startswith(pkg + os.sep):
            return True
        tb = tb.tb_next
    return False


def _compendium_probe(fn, facts, cj, domain: dict, rng, trials: int):
    """Empirical half of is_library_safe(<library>): sample the
    function's inputs (respecting a declared domain, and hitting the
    negative / out-of-unit boundary specials that trigger a covered
    library's nan regions), call f, and check the output is FINITE. A
    silent nan/inf produced through an unguarded call into a covered
    library function (numpy.sqrt on a negative, numpy.arcsin past 1),
    or a raise from inside the library itself (`_raised_by_library`), is
    the counterexample; a finite result on every trial holds, and a
    raise of the caller's own (a guard) is not the library failing.
    Declines when f does not call a covered function of the named
    library."""
    from .compendium import libraries_called
    library = cj.lhs.strip()
    if library not in libraries_called(fn, facts):
        return None

    # empty-sequence trials up front: an empty reduction (numpy.mean of
    # []) returns nan silently, and the random sampler draws 2..8-element
    # sequences, never the empty boundary. One empty trial per sequence
    # parameter catches it.
    empties = [p for p in facts.params
               if facts.param_kinds.get(p) in SEQUENCE_KINDS]

    held = _held_at_none(fn, facts, domain)

    def _sample(force_empty=None):
        point = {p: ([] if p == force_empty
                     else None if p in held
                     else _synth(facts.param_kinds.get(p, "scalar"), rng,
                                 (domain or {}).get(p)))
                 for p in facts.params}
        placed = _placed(point, rng, keep=(force_empty,))
        return [(placed or point)[p] for p in facts.params]

    def diagnosed(cx: str, filled: list) -> str:
        # the covered call's computation region, when the compendium
        # states one (numpy.exp is overflow-safe only for x <= 709.78)
        from .compendium import computation_diagnosis
        region = computation_diagnosis(fn, facts,
                                       dict(zip(facts.params, filled)))
        return f"{cx}; {region}" if region else cx

    def trial(_args):
        filled = _sample(empties.pop() if empties else None)
        try:
            with _pinned_float_env():
                out = _exits.call(fn, *filled)
        except Exception as e:
            if _raised_by_library(e, library):
                return diagnosed(f"{_fmt(tuple(filled), tuple(facts.params))}: raised "
                                 f"{type(e).__name__} inside {library}",
                                 filled)
            return None
        if _is_nonfinite(out):
            return diagnosed(f"{_fmt(tuple(filled), tuple(facts.params))}: output {out!r} is a "
                             f"silent non-finite value from an unguarded "
                             f"{library} call", filled)
        return True

    target = facts.params[0] if facts.params else ""
    return _probe_trials(fn, facts, target, domain, rng,
                         max(trials, len(facts.params) + 4), trial)


# --- the computation-safety hierarchy (P13): is_computation_safe(f) rolls
# up its children for one implementation; each child is adjudicated by
# execution, and a child's restriction form states the region where the
# computation is safe in that respect. -------------------------------


def _is_overflow_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                             relation: str, domain: dict | None = None,
                             tolerance: float | None = None):
    """Structural half of is_overflow_safe: decline. Whether a
    computation overflows is a fact about one number representation,
    established by executing it (P3, P13); a derive proof over the
    reals says nothing about it."""
    return None


def _overflow_probe(fn, facts, cj, domain: dict, rng: random.Random,
                    trials: int):
    """Empirical half of is_overflow_safe: the `_region_probe` with
    "does not overflow" (no infinity returned, no OverflowError) as
    the inside condition. The bare claim also tries the representation
    extremes the domain admits, where overflow lives."""
    if cj.lhs in facts.params:
        from .hazards import not_a_number
        reason = not_a_number(facts, cj.lhs, "is_overflow_safe")
        if reason is not None:
            return ("unknown", 0, reason)
    return _region_probe(fn, facts, cj, domain, rng, trials,
                         "is_overflow_safe")


def _is_recursion_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                              relation: str, domain: dict | None = None,
                              tolerance: float | None = None):
    """Structural half of is_recursion_safe: decline. The recursion
    limit is the runtime's, reached or not by executing the call."""
    return None


def _recursion_probe(fn, facts, cj, domain: dict, rng: random.Random,
                     trials: int):
    """Empirical half of is_recursion_safe: call fn at the corners of
    the declared domain (the far end of each numeric parameter first,
    where a recursion driven by it runs deepest) and at sampled points;
    a RecursionError at an admitted point is the counterexample. Any
    other raise is not the recursion limit and passes; so does a
    normal return. `is_recursion_safe(n)` focuses the corners on `n`,
    `is_recursion_safe(f)` takes every numeric parameter's."""
    from .gates import _fmt_point
    target = cj.lhs
    numeric = [p for p in facts.params
               if facts.param_kinds.get(p) not in (*SEQUENCE_KINDS, "string")]
    if target in facts.params:
        focus = [target]
    elif target == "f" and numeric:
        focus = numeric
    else:
        return None
    anchor = focus[0]
    corners: list = []
    for p in focus:
        ends = _interval_ends((domain or {}).get(p))
        if ends is not None:
            lo, hi = ends
            corners.extend((p, v) for v in (hi, lo, (lo + hi) / 2))
    state = {"i": 0}

    def trial(args):
        values = dict(zip(facts.params, args))
        values[anchor] = _synth(facts.param_kinds.get(anchor, "unknown"),
                                rng, (domain or {}).get(anchor))
        corner = None
        if state["i"] < len(corners):
            corner, v = corners[state["i"]]
            state["i"] += 1
            values[corner] = v
        values = _placed(values, rng, keep=(corner,))
        if values is None:
            return None
        try:
            call_args, call_kwargs = call_arguments(fn, facts.params, values)
            with _pinned_float_env():
                _exits.call(fn, *call_args, **call_kwargs)
        except RecursionError:
            return (f"{_fmt_point(values, list(facts.params))}: f raised "
                    f"RecursionError, the recursion limit is reached "
                    f"inside the declared domain")
        except Exception:
            return True
        return True

    verdict, checked, cx = _probe_trials(fn, facts, anchor, domain, rng,
                                         max(trials, len(corners)), trial)
    if verdict != "holds":
        return verdict, checked, cx
    return ("holds", checked, None, None,
            {"mathema.sampled": f"{checked} executed points, none reaching "
                                f"the recursion limit"})


#: computation-safety families named now and adjudicated in a later
#: release, with the question each answers
RESERVED_FAMILIES = {
    "is_precision_safe": "right in a narrower number representation",
    "is_order_invariant": "the same answer whatever the reduction order",
    "is_concurrency_safe": "runs correctly under concurrent calls",
    "is_representation_consistent": "the same answer across the "
                                    "computations the descriptor names",
}


def _reserved_note(name: str) -> str:
    """Why a reserved family reports skipped."""
    return (f"{name} ({RESERVED_FAMILIES[name]}) is reserved for a later "
            f"release and not checked in this one")


def _reserved_derive(fn, facts, lhs_src: str, rhs_src: str,
                     relation: str, domain: dict | None = None,
                     tolerance: float | None = None):
    """Structural half of a reserved family: decline."""
    return None


def _reserved_probe(name: str):
    """The empirical half of a reserved family: skipped, with the
    reason, so a claim naming it is a known claim, not a
    misspelling."""
    def probe(fn, facts, cj, domain: dict, rng: random.Random,
              trials: int):
        return "skipped", 0, _reserved_note(name)
    return probe


#: the children of is_computation_safe, in the order the roll-up runs
#: and reports them: the facts about one number representation that
#: answer "does the computation run on my domain". Each runs at every
#: target its suggestion gate names.
_COMPUTATION_CHILDREN = (
    "is_overflow_safe", "is_representation_safe", "is_recursion_safe")
_ALWAYS_RELEVANT_CHILDREN: frozenset = frozenset()

#: the definedness tree's roll-ups and views, each with its children:
#: is_numerically_defined (over the claim's number set: no pole, every
#: call inside its number set, every shape agreeing), is_input_safe
#: (missing, absent and empty inputs), and the views
#: is_finite_over_floats (no pole, no overflow)
_TREE_CHILDREN = {
    "is_numerically_defined": ("is_pole_safe", "is_number_set_safe",
                               "is_dimension_safe"),
    "is_input_safe": ("is_missing_safe", "is_absent_safe",
                      "is_empty_safe"),
    "is_finite_over_floats": ("is_pole_safe", "is_overflow_safe"),
    "is_computation_safe": _COMPUTATION_CHILDREN,
}

#: the children of a bare is_defined(f): it is also falsified where one
#: of these is, besides any failing call it sees itself
_DEFINED_CHILDREN = ("is_language_defined", "is_numerically_defined")


def _tree_children(fn, facts, cj, domain: dict, names) -> list:
    """Intent:
        The child claims a roll-up runs for this function: each child
        family at every target its suggestion gate names, and a roll-up
        child as its own whole-function claim, all over the roll-up's
        domain, premise and pseudo-infinity.
    """
    from . import families as _families
    from .conjecture import claim
    registry = _families.families()
    out: list = []
    for name in names:
        if name in ("is_missing_safe", "is_absent_safe"):
            # the policy gates, one claim over every parameter that
            # admits the kind
            from .policy import _admits
            kind = "absent" if name == "is_absent_safe" else "missing"
            if any(_admits(fn, p, kind) for p in facts.params):
                out.append(claim(f"{name}(f)", name=f"{name}[f]",
                                 route="best"))
            continue
        family = registry.get(name)
        if family is None:
            continue
        if name == "is_empty_safe":
            # every container parameter, guarded or not
            for target in facts.params:
                if facts.param_kinds.get(target) in (*SEQUENCE_KINDS,
                                                     "table"):
                    out.append(claim(f"{name}({target})",
                                     name=f"{name}[{target}]",
                                     route="best"))
            continue
        if name in _TREE_CHILDREN:
            if _tree_children(fn, facts, cj, domain, _TREE_CHILDREN[name]):
                out.append(claim(f"{name}(f)", name=f"{name}[f]",
                                 route="best"))
            continue
        answer = _families._guarded(
            family, "suggest_targets",
            lambda: _families._read_all(family.suggest_targets(fn, facts)))
        targets = _families._contract(family, _families._target_names, answer,
                                      "suggest_targets")
        if name == "is_overflow_safe" and "f" not in targets \
                and _computes_numbers(facts):
            # an overflow can come from any arithmetic, not only the
            # powers and functions the suggestion gate names: the
            # whole-function claim runs too
            targets.append("f")
        for target in targets:
            out.append(claim(f"{name}({target})",
                             name=f"{name}[{target}]", route="best"))
    return _over_parent(out, cj, domain)


def _computes_numbers(facts) -> bool:
    """Whether a function takes no parameter or a scalar number: one
    whose float64 run can overflow on its own arithmetic."""
    params = list(facts.params or [])
    return not params or any(
        facts.param_kinds.get(p) not in (*SEQUENCE_KINDS, "string", "bool",
                                         "table")
        for p in params)


def _tree_probe(names):
    """The empirical half of a roll-up over the children `names`
    (`_roll_up` of `_tree_children`)."""
    def probe(fn, facts, cj, domain: dict, rng: random.Random,
              trials: int):
        from ._premises import unguarded
        fn = unguarded(fn)
        return _roll_up(fn, facts,
                        _tree_children(fn, facts, cj, domain, names),
                        trials)
    return probe


def _tree_derive(fn, facts, lhs_src: str, rhs_src: str, relation: str,
                 domain: dict | None = None, tolerance: float | None = None):
    """Structural half of a roll-up: decline; the roll-up reads its
    children's verdicts (`_tree_probe`)."""
    return None


def _dimension_targets(fn, facts) -> list:
    """The is_dimension_safe suggestion gate: `f` when a parameter or
    the result has a shape (a `Vec`/`Mat` marker) or a parameter is a
    sequence."""
    from .types import shapes_from_signature
    try:
        shaped = shapes_from_signature(fn)
    except Exception:
        shaped = {}
    if shaped or any(k in SEQUENCE_KINDS
                     for k in (facts.param_kinds or {}).values()):
        return ["f"]
    return []


#: the words of a numpy (or mathema) error about operand shapes
_SHAPE_WORDS = ("shape", "broadcast", "aligned", "dimension", "mismatch")


def _shape_failure(exc) -> "str | None":
    """Why an exception is a shape failure, or None: an
    `enforce_dimensions` exit failure (the result broke its marker), or
    a ValueError about the operands' shapes. An entry DimensionError is
    the guard cutting the working domain, not a failure."""
    from .authoring import DimensionError
    if isinstance(exc, DimensionError):
        return f"the result has the wrong shape: {exc}" if exc.at_exit \
            else None
    if isinstance(exc, ValueError) and any(
            word in str(exc).lower() for word in _SHAPE_WORDS):
        return f"f raised ValueError ({exc})"
    return None


def _dimension_probe(fn, facts, cj, domain: dict, rng: random.Random,
                     trials: int):
    """Intent:
        Empirical half of is_dimension_safe(f): call fn with every
        shaped parameter drawn in the shape its binding or marker
        states (each named axis one size per call, shared across the
        parameters naming it) and report the first call whose operands
        or result do not fit (`_shape_failure`). Any other raise belongs
        to another family and passes.
    """
    from . import _shapes
    from .gates import _fmt_point
    from .types import shapes_from_signature
    try:
        markers = shapes_from_signature(fn)
    except Exception:
        markers = {}
    dims = {p: (_shapes.dims_of((domain or {}).get(p))
                or _shapes.dims_of(markers.get(p)))
            for p in facts.params}
    if not any(dims.values()) and not any(
            facts.param_kinds.get(p) in SEQUENCE_KINDS for p in facts.params):
        return None

    def trial(args):
        values = dict(zip(facts.params, args))
        sizes: dict = {}
        for p in facts.params:
            shape = dims.get(p)
            if not shape:
                continue
            fixed = [_shapes.fixed_size(d) or sizes.setdefault(
                d, rng.randint(1, 4)) for d in shape]

            element = (_typed_element_draw(fn, p, domain, rng)
                       or (lambda: rng.uniform(-10, 10)))

            def build(axis, fixed=fixed, element=element):
                if axis == len(fixed):
                    return element()
                return [build(axis + 1) for _ in range(fixed[axis])]
            values[p] = build(0)
        try:
            call_args, call_kwargs = call_arguments(fn, facts.params, values)
            _exits.call(fn, *call_args, **call_kwargs)
        except Exception as exc:
            why = _shape_failure(exc)
            if why is None:
                return True
            return f"{_fmt_point(values, list(facts.params))}: {why}"
        return True

    anchor = facts.params[0] if facts.params else None
    if anchor is None:
        return None
    verdict, checked, cx = _probe_trials(fn, facts, anchor, domain, rng,
                                         trials, trial)
    return verdict, checked, cx


def _is_computation_safe_derive(fn, facts, lhs_src: str, rhs_src: str,
                                relation: str, domain: dict | None = None,
                                tolerance: float | None = None):
    """Structural half of is_computation_safe: decline. The roll-up is
    the conjunction of executed facts and holds at best (P3)."""
    return None


def _computation_children(fn, facts, cj, domain: dict) -> list:
    """The child claims is_computation_safe runs for this function:
    every child at each target its suggestion gate names, over the
    roll-up's domain and pseudo-infinity."""
    return _tree_children(fn, facts, cj, domain, _COMPUTATION_CHILDREN)


def _over_parent(children: list, cj, domain: dict) -> list:
    """A roll-up's child claims over the roll-up's own domain, premise
    and pseudo-infinity."""
    from dataclasses import replace as _replace
    return [_replace(c, domain=dict(domain or {}),
                     assuming=getattr(cj, "assuming", "") or "",
                     pseudo_infinity=getattr(cj, "pseudo_infinity", None),
                     resolved_pseudo_infinity=getattr(
                         cj, "resolved_pseudo_infinity", None))
            for c in children]


def _computation_probe(fn, facts, cj, domain: dict, rng: random.Random,
                       trials: int):
    """Empirical half of is_computation_safe(f): the roll-up
    (`_roll_up`) of every relevant child (`_computation_children`)."""
    from ._premises import unguarded
    fn = unguarded(fn)
    return _roll_up(fn, facts, _computation_children(fn, facts, cj, domain),
                    trials)


def _repeatable_children(fn, facts, cj, domain: dict) -> list:
    """The child claims is_repeatable runs for this function, over the
    roll-up's domain: `is_reproducible` (same seed, same answer) when
    the function takes a seed or a generator (`seed_parameter`), else
    `is_deterministic` (same input, same answer), and `is_state_safe`
    always."""
    from .analysis import call_text
    from .conjecture import claim
    call = call_text(facts)
    first = ("is_reproducible" if seed_parameter(fn, facts) is not None
             else "is_deterministic")
    out = [claim(f"{call} == {call}", name=name, route="best")
           for name in (first, "is_state_safe")]
    return _over_parent(out, cj, domain)


def _is_repeatable_derive(fn, facts, lhs_src: str, rhs_src: str,
                          relation: str, domain: dict | None = None,
                          tolerance: float | None = None):
    """Intent:
        is_repeatable from its children (`_repeatable_children`), each
        examined: falsified when a child is, with that child's witness;
        proven when every child is proven; undecided otherwise, naming
        the undecided children.
    """
    from .conjecture import check_conjectures
    from .symbolic import ProofResult
    children = _repeatable_children(fn, facts, None, domain or {})
    probes = check_conjectures(fn, children, facts=facts)
    meta = {"mathema.children": {p.name: p.verdict for p in probes}}
    for p in probes:
        if p.verdict == "falsified":
            return ProofResult("disproven",
                               sketch=f"{p.name} is falsified",
                               counterexample=f"{p.name}: {p.counterexample}",
                               meta=meta)
    if all(p.verdict == "proven" for p in probes):
        return ProofResult("proven", sketch="; ".join(
            f"{p.name}: proven" for p in probes), meta=meta)
    return ProofResult("undecided", sketch="; ".join(
        f"{p.name}: {p.verdict} ({p.note or p.sketch or 'no reason given'})"
        for p in probes if p.verdict != "proven"), meta=meta)


def _roll_up(fn, facts, children: list, trials: int):
    """Intent:
        Adjudicate a roll-up's child claims in one nested
        `check_conjectures` call and roll the verdicts up: any child
        falsified falsifies the roll-up with that child's name and
        witness; every child proven proves it; otherwise it takes the
        weakest child's verdict (holds, else unknown). The note lists
        each child's verdict and `meta["mathema.children"]` carries them
        as a mapping. None when there are no children.
    """
    from ._premises import unguarded
    from .conjecture import check_conjectures
    if not children:
        return None
    probes = check_conjectures(unguarded(fn), children, facts=facts,
                               trials=trials)
    verdicts = {p.name: p.verdict for p in probes}
    checked = sum(p.n or 0 for p in probes)
    meta = {"mathema.children": verdicts,
            "mathema.sampled": ", ".join(f"{n}: {v}"
                                         for n, v in verdicts.items())}
    failed = [p for p in probes if p.verdict == "falsified"]
    if failed:
        first = failed[0]
        cause = (first.stratum or {}).get("cause")
        if cause:
            meta["mathema.cause"] = cause
        return ("falsified", checked,
                f"{first.name}: {first.counterexample}", None, meta)
    if all(v == "proven" for v in verdicts.values()):
        return ("proven", checked, None,
                "every child is proven: " + ", ".join(verdicts), meta)
    if all(v in ("holds", "proven") for v in verdicts.values()):
        return "holds", checked, None, None, meta
    return "unknown", checked, None, None, meta


def _register_builtin_claim_families() -> None:
    from . import families as _families
    import functools as _functools
    from .matrices import PROPERTIES as _MATRIX_PROPS
    _matrix_family = MatrixPropertyFamily()
    for _name in _MATRIX_PROPS:
        _families.register(_name, _matrix_family)
    # output-contract predicates over a function's OUTPUT value
    for _oname, _ocheck in _OUTPUT_CHECKS.items():
        _families.register(_oname, OutputPredicateFamily(_oname, _ocheck))
    _families.register("monotonic_increasing", _NamedClaimFamily(
        "monotonic_increasing",
        {"probe:algorithmic": _runs_the_function(
            _functools.partial(_monotone_probe, increasing=True))}))
    _families.register("monotonic_decreasing", _NamedClaimFamily(
        "monotonic_decreasing",
        {"probe:algorithmic": _runs_the_function(
            _functools.partial(_monotone_probe, increasing=False))}))
    for _kind in ("affine", "convex", "concave"):
        _families.register(_kind, _NamedClaimFamily(
            _kind, {"probe:algorithmic": _runs_the_function(
                _functools.partial(_second_difference_probe, kind=_kind))}))
    _defined = _NamedClaimFamily(
        "is_defined", {"derive": _is_defined_derive,
                       "probe:algorithmic": _runs_the_function(_is_defined_probe)})
    # the bare `is_defined(f)` is one question about the whole function
    # (the derive half reads the body's raise regions, the probe half
    # samples every parameter jointly), so it is not expanded into a
    # conjunction over the parameters
    _defined.whole_function = True
    _families.register("is_defined", _defined)
    # the computation-safety members, one SafetyFamily each: the
    # derive/probe halves and the suggestion gate are the member's
    # injected parts, and every half runs inside the family verdict
    # contract. is_missing_safe carries a real probe fallback, unlike
    # the other two domain-safety predicates: its runtime half
    # (calling fn with a literal NaN) is empirical, so it reports
    # under a probe route, never relabeled as derive.
    _families.register("is_numerically_stable", SafetyFamily(
        "is_numerically_stable", derive=_is_numerically_stable_derive,
        probe=_runs_the_function(_accuracy_probe)))
    _families.register("is_number_set_safe", SafetyFamily(
        "is_number_set_safe", derive=_is_number_set_safe_derive,
        probe=_runs_the_function(_builtin_probe),
        suggest_targets=_restricted_domain_targets))
    _families.register("is_pole_safe", SafetyFamily(
        "is_pole_safe", derive=_is_pole_safe_derive,
        probe=_runs_the_function(_pole_probe),
        suggest_targets=_pole_bearing_params))
    _families.register("is_missing_safe", SafetyFamily(
        "is_missing_safe", derive=_is_missing_safe_derive,
        probe=_runs_the_function(_missing_probe),
        suggest_targets=lambda fn, facts: _missing_guard_params(facts)))
    from .hazards import _type_discipline_params
    # is_overflow_safe: no infinity and no OverflowError from finite
    # inputs (P13); its restriction form states the region where the
    # computation stays in float range, the row a
    # compendium carries for numpy.exp. Suggested wherever a parameter
    # is raised to a power or reaches an overflow-prone function.
    from .hazards import _overflow_targets
    _families.register("is_overflow_safe", SafetyFamily(
        "is_overflow_safe", derive=_is_overflow_safe_derive,
        probe=_runs_the_function(_overflow_probe),
        suggest_targets=_overflow_targets))
    _families.register("is_representation_safe", SafetyFamily(
        "is_representation_safe", derive=_is_representation_safe_derive,
        probe=_runs_the_function(_representation_probe),
        suggest_targets=_type_discipline_params))
    from .hazards import _emptiness_guard_params
    _families.register("is_empty_safe", SafetyFamily(
        "is_empty_safe", derive=_is_empty_safe_derive,
        probe=_runs_the_function(_empty_probe),
        suggest_targets=lambda fn, facts: _emptiness_guard_params(facts)))
    # is_language_defined fuzzes a string parameter and shrinks any
    # crash to a minimal witness, so its empirical verdict is stamped
    # probe:minimal_example. Suggested for every bare-string parameter.
    from .hazards import _string_input_params
    _families.register("is_language_defined", SafetyFamily(
        "is_language_defined", derive=_is_language_defined_derive,
        probe=_runs_the_function(_arbitrary_input_probe),
        suggest_targets=lambda fn, facts: _string_input_params(facts),
        probe_route="probe:minimal_example"))
    # is_recursion_safe: no RecursionError over the domain, suggested
    # when the body calls itself; `(f)` is one claim over the whole
    # function, not a conjunction over its parameters
    from .hazards import _recursion_targets
    _families.register("is_recursion_safe", SafetyFamily(
        "is_recursion_safe", derive=_is_recursion_safe_derive,
        probe=_runs_the_function(_recursion_probe),
        suggest_targets=_recursion_targets, whole_function=True))
    # is_library_safe(<library>): the function never silently produces
    # a non-finite output (nan/inf) through an unguarded call into a
    # compendium-covered library function. Parameterised by library
    # (is_library_safe[numpy]); expandable by adding a compendium YAML.
    from .compendium import libraries_called as _libs_called
    _families.register("is_library_safe", SafetyFamily(
        "is_library_safe", derive=_is_library_safe_derive,
        probe=_runs_the_function(_compendium_probe),
        suggest_targets=lambda fn, facts: sorted(_libs_called(fn, facts))))
    # excluded_outside_domain is never battery-suggested (no
    # suggest_targets): it is declared, by the author, the
    # `excluding` keyword, or @enforce_domain's auto-declaration
    _families.register("excluded_outside_domain", SafetyFamily(
        "excluded_outside_domain", derive=_excluded_outside_domain_derive,
        probe=_runs_the_function(_excluded_probe)))
    # excluded_outside_likeness is declared only by the enforce_domain
    # likeness guard and decided from the wrapper alone
    _families.register("excluded_outside_likeness", SafetyFamily(
        "excluded_outside_likeness", derive=_excluded_outside_likeness_derive))
    # for_each is declared only by enforce_domain for a parameter
    # declared for_each, and decided by running the function
    _families.register("for_each", SafetyFamily(
        "for_each", derive=_for_each_derive,
        probe=_runs_the_function(_for_each_probe)))
    # the stateless cluster's name-keyed members (claim NAMES, not
    # predicate relations), decided by examining the source only:
    # is_deterministic (what flows in), is_reproducible (the same up to
    # a seed or generator the function takes), is_state_safe (what
    # flows out)
    for _name, _derive in (("is_deterministic", _is_deterministic_derive),
                           ("is_reproducible", _is_reproducible_derive),
                           ("is_state_safe", _is_state_safe_derive)):
        _families.register(_name, SafetyFamily(
            _name, derive=_derive, whole_function=True, examined_only=True))
    # reserved: named now, adjudicated later, never suggested; a
    # platform (GPU, JIT, distributed) is named in the bracketed
    # computation descriptor, never in a family name
    for _rname in RESERVED_FAMILIES:
        _families.register(_rname, SafetyFamily(
            _rname, derive=_reserved_derive,
            probe=_reserved_probe(_rname), whole_function=True,
            reserved=_reserved_note(_rname)))
    _families.register("is_computation_safe", SafetyFamily(
        "is_computation_safe", derive=_is_computation_safe_derive,
        probe=_runs_the_function(_computation_probe),
        whole_function=True))
    # the definedness tree: is_dimension_safe (operands and result
    # agree in shape), the roll-ups is_numerically_defined and
    # is_input_safe, and the view is_finite_over_floats
    _families.register("is_dimension_safe", SafetyFamily(
        "is_dimension_safe", derive=_tree_derive, probe=_runs_the_function(_dimension_probe),
        suggest_targets=_dimension_targets, whole_function=True))
    for _tname, _tchildren in _TREE_CHILDREN.items():
        if _tname == "is_computation_safe":
            continue
        _families.register(_tname, SafetyFamily(
            _tname, derive=_tree_derive, probe=_runs_the_function(_tree_probe(_tchildren)),
            whole_function=True))
    # is_repeatable is the roll-up for "is it repeatable": the seed
    # decides whether its first child is is_reproducible or
    # is_deterministic, and is_state_safe always joins; declared by the
    # author, never battery-suggested
    _families.register("is_repeatable", SafetyFamily(
        "is_repeatable", derive=_is_repeatable_derive,
        whole_function=True, examined_only=True))
