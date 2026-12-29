# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Adjudication by visiting every point a finite domain admits.

A claim quantified over a finite declared domain does not need a
symbolic argument at all. `for n in [30,30] subset Z, f(n) == 0` states
one fact about one input; `for r1 in [0,2] subset Z, r2 in [0,4]
subset Z, ...` states fifteen. Enumerating those points and evaluating
the claim at each is not sampling, it is a complete argument over the
whole region the author declared, so it earns `proven` rather than
`holds`.

A proof is about the mathematics, so each point is decided exactly:
the function run on the point's exact value (the number as written),
the claim's literals exact, `==` as equality and `~=` within ε. The
float computation's allowance belongs to the computation line, so a
point where the float result passes within it while the exact value
misses is a falsification, and a point where the function gives no
exact value (a float it computed) leaves the sweep at holds.

That distinction is the entire point of this module, and it rests on
three things being true at once: the domain is genuinely finite (an
integer-typed interval or a discrete set, never a real interval), the
sweep visits all of it (never a prefix), and the function is pure, so
one evaluation per point is the whole story. Any of the three failing
means declining, because a sweep that is partial, or over a region
larger than it thinks, is a sampling loop wearing a proof label.

The evaluation itself is the corroboration gate's own point evaluator
(`gates._point_evaluator`), which calls the real function and decides
the claim's relation at a concrete point. Reusing it means a verdict
here rests on exactly the same machinery a falsification's witness
does, rather than a second, subtly different reading of the claim.
"""
from __future__ import annotations

import itertools
import math

from . import _corrections
from ._exact_side import holds_number
from ._exits import call, exception_name
from .domain import _as_domain, _set_sentinels, finite_members
from .probing import ExecutedMissing, LastCall, executed_missing, with_executed
from .symbolic import ProofResult

__all__ = ["BEYOND_PRECISION", "BRUTE_FORCE_POINT_BUDGET", "brute_force_proof",
           "ground_proof"]

#: the meta key of a sweep where some point with no exact value missed
#: the relation beyond float64's precision there, for a claim with no
#: `~=` and no declared tolerance: `largest_delta`, `at`, `precision`
#: and `offer`, the ε a `~=` would need to cover that miss
BEYOND_PRECISION = "mathema.sweep_beyond_precision"  # :draft

#: why a point with no exact value leaves a sweep unknown: its float64
#: result misses a relation with no tolerance at all, its gap is past
#: the tolerance by no more than float64's precision there, or its gap
#: past the tolerance and that precision was not reproduced by a run in
#: a child process
NONZERO_MISS = "nonzero miss"  # :draft
WITHIN_ROUNDING = "within rounding"  # :draft
NOT_REPRODUCED = "not reproduced"  # :draft
#: why a point with no exact value whose float64 sides fail a strict
#: relation (`<`, `>`, `!=`) by no more than float64's precision there
#: leaves a sweep unknown: rounding can make distinct values one float
STRICT_ROUNDING = "strict within rounding"  # :draft

#: the meta key of a sweep's point where the claim holds read exactly
#: and its float64 computation fails past the tolerance and float64's
#: precision, reproduced in a child process: `at`, `counterexample`,
#: `gap`, `tolerance` and `precision`, the witness of the claim's
#: computation line
COMPUTATION_WITNESS = "mathema.computation_witness"  # :draft
#: the meta key of a ground claim whose own call failed its relation in
#: float64 though the result reads otherwise (the exact reading decided
#: it, or the failure was held back): the witness, for the probe route,
#: where the float run is the result
FLOAT_FAILURE = "mathema.float_failure"  # :draft
#: the meta key, beside `mathema.reproduced_in`, of a counterexample
#: found in float64 that no child process could re-run (f defined in
#: `__main__`, a lambda, a function defined inside another): why, as
#: `not re-run in a fresh process: ...`; the falsification stands,
#: uncorroborated
NOT_REPRODUCED_KEY = "mathema.not_reproduced"  # :draft

#: the most points one claim's sweep will visit. A domain larger than
#: this declines rather than being truncated: the budget bounds the work
#: mathema will do, never the region a verdict covers.
BRUTE_FORCE_POINT_BUDGET = 100_000
#: the most points of a finite domain the sweep runs every one of; a
#: larger domain runs its discontinuities and a seeded sample instead,
#: and says so. A count, so whether a domain is swept whole does not
#: depend on how busy the machine is
SWEEP_POINT_BUDGET = 40_000  # :draft
#: the wall-clock seconds a listed value's sweep may spend
_SWEEP_SECONDS = 8.0
#: the points a partial sweep executes beyond the discontinuities
_PARTIAL_SAMPLE = 2000


def _sweep_grid(params: list, cj_domain: dict, budget: int,
                resolution: "dict | None" = None):
    """Intent:
        `{param: (value, ...)}` for every parameter, when each one's
        declared domain is finite and their product is within `budget`.
        `None` when any parameter is unbounded, real-typed, or the grid
        is too large. A finite set's listed sentinels are visited as the
        real values they stand for, read from `resolution` (`{param:
        domain.MissingDefaults}`): `None` for absence, one value per
        member of the hole class.

    Notes:
        The product is checked as it grows rather than after, so a
        domain built from several wide integer ranges declines without
        first materialising the members of all of them.
    """
    grid: dict = {}
    total = 1
    for p in params:
        bound = cj_domain.get(p)
        if bound is None:
            return None            # undeclared, so unbounded
        policy = (resolution or {}).get(p)
        members = finite_members(bound, budget,
                                 members=policy.members if policy else None,
                                 absence=policy.absence if policy else ())
        if members is None:
            return None
        total *= len(members)
        if total > budget:
            return None
        grid[p] = members
    return grid


def _within_path_bindings(grid: dict, cj_domain: dict) -> tuple:
    """Intent:
        `(grid, no_value)`: the grid with each parameter's members kept
        only where the claim's path bindings on it hold (a binding is a
        filter on a language's members), and how many members were
        left out because a path reached no value (an index past the
        end, a field holding None) the bound does not admit.
    """
    from .domain import path_bindings_verdict
    no_value = 0
    out = dict(grid)
    for p, members in grid.items():
        if not any(k.startswith(p + ".") or k.startswith(p + "[")
                   for k in cj_domain):
            continue
        kept = []
        for v in members:
            said = path_bindings_verdict(v, p, cj_domain)
            if said is None:
                kept.append(v)
            elif said == "no value":
                no_value += 1
        out[p] = tuple(kept)
    return out, no_value


def _tried(grid: dict) -> dict:
    """`{"mathema.missing": {"tried": {param: [value, ...]}}}` for the
    missing values a sweep executes, empty when it executes none."""
    from .domain import is_missing
    tried = {p: [repr(v) for v in values if is_missing(v)]
             for p, values in grid.items()}
    tried = {p: v for p, v in tried.items() if v}
    return {"mathema.missing": {"tried": tried}} if tried else {}


def _points(n: int) -> str:
    return "one point" if n == 1 else f"{n} points"


def _point_words(point: dict) -> str:
    from ._missing_words import point_shown
    return point_shown(point)


def _membership_words(rhs: str, wanted: bool) -> str:
    """`is missing`, `is absent`, `is in {0, 1}`, or their negations."""
    text = (rhs or "").strip()
    word = {"{missing}": "missing", "{∅}": "missing", "{absent}": "absent",
            "{None}": "absent"}.get(text.replace(" ", ""))
    if word:
        return f"is {word}" if wanted else f"is not {word}"
    return f"is {'' if wanted else 'not '}in {text}"


class _Scope:
    """Where a sweep's finite points came from, in words: the claim's
    own binding (`the claim ranges over 3 points`), the function's
    domain (`the function's domain has 3 points`: its annotation, a
    guard to a set, or a domain the check was given), or the two
    together for a claim binding some parameters and not others."""

    def __init__(self, cj, names: list):
        bound = set(getattr(cj, "domain", None) or {})
        claimed = [n for n in names if n in bound]
        if len(claimed) == len(names):
            self.kind = "claim"
        elif not claimed:
            self.kind = "function"
        else:
            self.kind = "both"

    def has(self, n: int) -> str:
        """How many points the sweep covers, named by their source:
        `the claim ranges over 3 points`, `the function's domain has 3
        points`."""
        if self.kind == "claim":
            return f"the claim ranges over {_points(n)}"
        if self.kind == "function":
            return f"the function's domain has {_points(n)}"
        return (f"the claim's binding with the function's domain gives "
                f"{_points(n)}")

    def holds(self) -> str:
        """The subject a holding claim is then named by."""
        return "it" if self.kind == "claim" else "the claim"

    def where(self) -> str:
        """The swept region named by its source: `the claim's finite
        scope`, `the function's finite domain`, or the two together."""
        return {"claim": "the claim's finite scope",
                "function": "the function's finite domain",
                "both": "the claim's binding with the function's finite "
                        "domain"}[self.kind]

    def ran(self, n: int) -> str:
        """The swept points as the subject of a sentence saying they
        were run: `all 3 points were run` when the claim itself lists
        them (its own line shows the set), else every point of the
        region named by its source, `every point of the function's
        finite domain (3 points) was run`."""
        if self.kind == "claim":
            return ("the one point was run" if n == 1
                    else f"all {_points(n)} were run")
        return f"every point of {self.where()} ({_points(n)}) was run"

    def quantifier(self, names: list, n: int) -> str:
        """The `∀` line of a proof over the swept points."""
        return f"∀ {', '.join(names)} in {self.where()} ({_points(n)})"


def _holds_at(total: int, judged: list, scope: _Scope) -> str:
    """The proof sketch of a claim checked at every point of a finite
    set, counting the points where the function gave no value to
    compare apart from the ones the claim was compared at."""
    others = total - len(judged)
    if others == 0:
        if total == 1:
            return (f"{scope.has(1)}, {_point_words(judged[0])}, "
                    f"and {scope.holds()} holds there")
        return f"{scope.has(total)}, and {scope.holds()} holds at every one"
    where = (_point_words(judged[0]) if len(judged) == 1
             else f"the {len(judged)} points where f returns a value")
    rest = ("the other point gives no value, so it is recorded, not compared"
            if others == 1 else
            f"the other {others} give no value, so they are recorded, not compared")
    return f"{scope.has(total)}; {scope.holds()} holds at {where}, and {rest}"


def _lists_a_sentinel(cj_domain: dict, names: list) -> bool:
    """Whether any swept parameter's finite set lists a sentinel."""
    return any(cj_domain.get(n) is not None
               and _set_sentinels(_as_domain(cj_domain[n])) for n in names)


def _orders_no_elements(cj, sides) -> bool:
    """Whether the claim is an ordering and a side at this point is a
    value with no elements, where no ordering holds."""
    from .probing import orders_nothing
    if cj.relation not in ("<", "<=", ">", ">=") or sides is None:
        return False
    return orders_nothing(*sides)


def _literal_arguments(cj, params, names: list) -> dict:
    """`{parameter: value}` for each parameter the claim's call of f
    fills with a literal (`f([1, 2], k)` fills the first with `[1,
    2]`), positional or by keyword, leaving out the point's own
    coordinates `names`."""
    import ast
    params = list(params or ())
    out: dict = {}
    for text in (getattr(cj, "lhs", None), getattr(cj, "rhs", None)):
        try:
            tree = ast.parse(str(text), mode="eval") if text else None
        except SyntaxError:
            continue
        for node in ast.walk(tree) if tree is not None else ():
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "f"):
                continue
            given = list(zip(params, node.args)) + [
                (k.arg, k.value) for k in node.keywords if k.arg in params]
            for param, arg in given:
                if param in names or param in out:
                    continue
                try:
                    out[param] = ast.literal_eval(arg)
                except (ValueError, SyntaxError, TypeError):
                    continue
    return out


def _witness_at(point: dict, names: list, sides,
                no_value: "str | None" = None) -> str:
    """The witness of a failed point: the point, with why a side has no
    value there when one has none (`no_value`, a None the return type
    does not declare), else with the two sides it failed with when one
    of them is a vector of one element, since the point alone does not
    show the mismatch."""
    from .gates import _fmt_point
    from ._corrections import element_spellings
    at = _fmt_point(point, names)
    if no_value:
        return f"{at}: {no_value}"  # :draft
    if sides is not None and element_spellings("f == 0", *sides):
        return f"{at}: {sides[0]!r} vs {sides[1]!r}"
    return at


def _named_points(points: list) -> str:
    """Points in words: every one up to three, then `and N more`."""
    if len(points) <= 3:
        return (", ".join(points[:-1]) + " and " + points[-1]
                if len(points) > 1 else points[0])
    return f"{', '.join(points[:3])} and {len(points) - 3} more"


def _empty_ordering_disproof(cj, empty_failures: list, other_failure, judged,
                             exact_miss, names: list, plan, checked: int,
                             grid, counted: dict, deps) -> "ProofResult":
    """The disproof of an ordering that fails where its result has no
    elements: the first such point is the witness, with the sides there.
    The sketch names the empty points and says what is known of the
    others."""
    from .gates import _fmt_point
    point, (lv, rv) = empty_failures[0]
    at = _fmt_point(point, names)
    where = ("found by checking every point of a finite domain"
             if plan is None else
             f"found among the points run {plan.coverage.words(checked)}")
    empties = _named_points([_fmt_point(pt, names)
                             for pt, _ in empty_failures])
    if other_failure is not None:
        rest = f"; it also fails at {_fmt_point(other_failure, names)}"
    elif judged and exact_miss is None and plan is None:
        rest = "; it holds at every other point of the domain"
    else:
        rest = ""
    return ProofResult(
        "disproven",
        sketch=(f"the claim fails at {empties}, where {lv!r} {cj.relation} "
                f"{rv!r} has no element to order and an ordering over an "
                f"empty value does not hold, {where}{rest}"),
        counterexample=f"{at}: {lv!r} vs {rv!r}",
        witness=dict(point),
        meta=with_executed(
            {"mathema.derive_route": "brute_force",
             "mathema.witness_executed": True, **_tried(grid), **counted},
            executed_missing(deps)))


def _raised_at(fn, facts, point: dict) -> "str | None":
    """The exception type the function raises when called with `point`
    as its arguments, or None when it returns (or the point does not
    name every parameter)."""
    if any(p not in point for p in facts.params):
        return None
    try:
        call(fn, *[point[p] for p in facts.params])
    except Exception as e:
        return type(e).__name__
    return None


def _exactly_at(cj, evaluate, point: dict) -> tuple:
    """Intent:
        `(holds, sides)`: the claim at `point` decided in exact
        arithmetic (`conjecture._exact_relation`), its coordinates read
        as written and the function run on those exact values
        (`evaluate.exact_as_written`), under the fast wall-clock cap.
        `(None, None)` when a side has no exact value there (a float
        the function computed, a square root, a value that is not a
        number) or the cap fires.
    """
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .conjecture import _exact_relation
    written = getattr(evaluate, "exact_as_written", None)
    if written is None:
        return None, None
    try:
        sides = _with_timeout(lambda: written(point), FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None, None
    if sides is None:
        return None, None
    try:
        held = _exact_relation(cj, sides[0], sides[1])
    except (TypeError, ValueError, ArithmeticError):
        return None, None
    return held, (sides if held is not None else None)


class _Precision:
    """How far the floats of an exhaustive sweep missed the relation:
    the largest delta over the points compared and the allowance applied
    at that point (`gates` evaluate's `last_precision`, from
    `_allowance.float_miss`), as the `mathema.sweep_precision` record:
    `points` compared, `largest_delta`, `allowance`, `at` (the point of
    the largest delta) and `representation` (`float64`)."""

    def __init__(self):
        self.points = 0
        self.miss = None
        self.allowance = None
        self.at = None
        # at the points with no exact value: `(miss, precision, where,
        # words, detail)` of the largest miss within float64's precision
        # (`_allowance.precision_miss`)
        self.within = None
        # the points with no exact value that leave the sweep unknown:
        # `(why, gap, precision, where, tolerance, reason)`, `why` one
        # of `NONZERO_MISS`, `WITHIN_ROUNDING`, `NOT_REPRODUCED`
        self.held_back: list = []
        # float64's precision at each point with no exact value measured,
        # by its text: `_float64_at`'s detail
        self.details: dict = {}
        # the largest float64 precision over the points with no exact
        # value
        self.widest = None

    def add(self, measured, where) -> None:
        """Count a point's `(miss, allowance)`, `where` its text or a
        callable giving it; None (no numbers compared) counts nothing."""
        if measured is None:
            return
        gap, allowance = measured
        self.points += 1
        if self.miss is None or gap > self.miss:
            self.miss, self.allowance = gap, allowance
            self.at = where() if callable(where) else where

    def inexact(self, measured, where) -> None:
        """Count a point with no exact value at its `(miss, precision,
        words, detail)` (`_float64_at`), `where` its text or a callable
        giving it; None (no numbers compared) counts nothing."""
        if measured is None:
            return
        miss, bound, words, detail = measured
        at = where() if callable(where) else where
        self.details[at] = dict(detail)
        where = at
        if self.widest is None or bound > self.widest:
            self.widest = bound
        if miss <= bound and (self.within is None or miss > self.within[0]):
            self.within = (miss, bound, where() if callable(where) else where,
                           words, detail)

    def meta(self, proven: bool = False, cj=None) -> dict:
        """The `mathema.sweep_precision` record; for a sweep `proven`
        within float64 it also carries `precision`, float64's precision
        at the point with no exact value whose miss was largest
        (`_float64_at`'s detail: `bound`, `factor`, `magnitude`,
        `kappa`, `returned`)."""
        if self.points == 0:
            return {}
        found = {"points": self.points, "largest_delta": self.miss,
                 "allowance": self.allowance, "at": self.at,
                 "representation": "float64"}
        if proven and self.within is not None:
            found["precision"] = dict(self.within[4])
        if proven and cj is not None:
            used = tolerance_used(cj, self.widest)
            if used is not None:
                found["tolerance"] = used
        return {"mathema.sweep_precision": found}

    def hold_back(self, why: str, gap: float, bound: float, where,
                  tolerance: "float | None" = None,
                  reason: "str | None" = None) -> None:
        """Count a point with no exact value that leaves the sweep
        unknown (`held_back`), `where` its text or a callable giving it."""
        self.held_back.append((why, gap, bound,
                               where() if callable(where) else where,
                               tolerance, reason))

    def held_back_meta(self) -> dict:
        """The `BEYOND_PRECISION` record and the `mathema.sweep_precision`
        record at the largest gap of a point held back."""
        why, gap, bound, where, tolerance, _reason = max(
            self.held_back, key=lambda h: h[1])
        return {BEYOND_PRECISION: {"why": why, "largest_delta": gap,
                                   "at": where, "precision": bound,
                                   "tolerance": tolerance,
                                   "offer": covering_epsilon(
                                       gap, above=tolerance)},
                "mathema.sweep_precision": {
                    "points": self.points, "largest_delta": gap,
                    "allowance": self.allowance, "at": where,
                    "representation": "float64",
                    **({"precision": self.details[where]}
                       if where in self.details else {})}}

    def held_back_words(self, ran: str) -> str:
        """Intent:
            The sketch of a sweep left unknown by points with no exact
            value (`held_back`): for each reason, its largest gap and
            its point, and what would let the claim state the value: for
            a relation with no tolerance, the `~=` whose ε covers the
            miss (saying when the default does); past ε by no more than
            float64's precision, a larger ε; and, for a gap a child
            process did not reproduce, why.
        """
        from .records import delta_text
        clauses = []
        for why in (NONZERO_MISS, WITHIN_ROUNDING, STRICT_ROUNDING,
                    NOT_REPRODUCED):
            found = [h for h in self.held_back if h[0] == why]
            if not found:
                continue
            _w, gap, bound, where, tolerance, reason = max(
                found, key=lambda h: h[1])
            offer = covering_epsilon(gap, above=tolerance)
            if why == NONZERO_MISS:
                default = (", the default, so ~= as written covers it"  # :draft
                           if offer == _default_epsilon() else "")
                clauses.append(
                    f"at {where} the float64 computation misses the "  # :draft
                    f"relation by {delta_text(gap)} and the value has no "
                    f"exact reading, and a relation with no tolerance is "
                    f"proven within float64 only where the computation "
                    f"lands on it exactly; to state the value within a "
                    f"tolerance, write the claim as ~= with ε = "
                    f"{_epsilon_text(offer)}{default}")
            elif why == STRICT_ROUNDING and gap == 0 and bound == 0:
                clauses.append(
                    f"at {where} the two sides are equal in float64 and "  # :draft
                    f"the value has no exact reading, so the float64 run "
                    f"may have made distinct values one")
            elif why == STRICT_ROUNDING:
                clauses.append(
                    f"at {where} the float64 sides fail the strict relation "  # :draft
                    f"by {delta_text(gap)}, no more than float64's "
                    f"precision there ({delta_text(bound)}), and the value "
                    f"has no exact reading, so the rounding of the float64 "
                    f"run may explain it: distinct values can round to one "
                    f"float")
            elif why == WITHIN_ROUNDING:
                clauses.append(
                    f"at {where} the float64 gap of {delta_text(gap)} is "  # :draft
                    f"past the tolerance {_epsilon_text(tolerance)} by no "
                    f"more than float64's precision there "
                    f"({delta_text(bound)}), so the rounding of the float64 "
                    f"run may explain it; raise ε to cover it (ε = "
                    f"{_epsilon_text(offer)})")
            elif gap == math.inf:
                clauses.append(
                    f"at {where} the float64 computation gives an infinity "  # :draft
                    f"or a NaN, but a run of that call in a fresh child "
                    f"process did not reproduce it ({reason}), so it is no "
                    f"counterexample")
            else:
                clauses.append(
                    f"at {where} the float64 gap of {delta_text(gap)} is "  # :draft
                    f"past the tolerance {_epsilon_text(tolerance)} and "
                    f"float64's precision there ({delta_text(bound)}), but "
                    f"a run of that call in a fresh child process did not "
                    f"reproduce it ({reason}), so it is no counterexample")
        return (f"{ran} in float64; " + "; ".join(clauses)  # :draft
                + ", so the sweep proves nothing")

    def capped_words(self, ran: str, point: str, call: str, cj=None) -> str:
        """Intent:
            The sketch of a sweep proven within float64, stating the cap
            for a reader downstream: the swept points (`ran`, `all 3
            points were run`, `_Scope.ran`) ran in float64 and the claim
            held at each, the largest delta against its allowance, the
            largest miss at a point with no exact value against
            float64's precision there, and the `point` (its `call`) that
            could not be computed exactly, below which delta a
            difference would not show, and, given the claim `cj`, the
            tolerance its points were judged by (`tolerance_words`).
        """
        from .records import delta_text
        delta = delta_text(self.miss)
        # with no delta shown, what would not show is anything below
        # float64's own resolution at these values
        below = (f"below {delta}" if self.miss else
                 "below float64's resolution at these values")
        within = ""
        if self.within is not None:
            miss, bound, where, words, _detail = self.within
            within = (f", and within float64's precision at every point "
                      f"with no exact value (a miss of {delta_text(miss)} "
                      f"against {delta_text(bound)}, {words}, at {where})")
        held = "held at each" if not self.miss else \
            "held at each within its allowance"
        return (f"{ran} in float64 "
                f"and the claim {held}; the largest delta was {delta} "
                f"against an allowance of {delta_text(self.allowance)}"
                f"{within}. The "
                f"value at {point} could not be computed exactly ({call}), "
                f"so this proof is capped at within_float64: a difference "
                f"{below} would not show"
                + (f"; the tolerance used is {tolerance_words(cj)}"  # :draft
                   if cj is not None and self.within is not None else ""))


class _Kappa:
    """The condition number of a function at the points of one sweep
    (`_conditioning.condition_at`), with the magnitude of the value the
    function returns there, read only where a miss needs them; once the
    condition number cannot be read at one point it is not tried again
    in the sweep."""

    def __init__(self, cj, fn, facts):
        self.cj, self.fn, self.facts = cj, fn, facts
        self.unreadable = False

    def params(self) -> list:
        """The function's parameters, in order."""
        return list(getattr(self.facts, "params", None) or [])

    def at(self, point: dict, reference: float) -> "tuple | None":
        """`(kappa, |f(point)|)` at the arguments `point` gives each
        parameter, or None when either cannot be read: the condition
        number is unknown, or the function's value there is not a finite
        real number."""
        from ._conditioning import claim_reduces, condition_at
        if self.unreadable or self.fn is None or self.facts is None:
            return None
        params = self.params()
        if not params or any(p not in point for p in params):
            return None
        try:
            kappa, _how = condition_at(self.fn, self.facts, point, reference,
                                       reduces=claim_reduces(self.cj))
        except Exception:
            kappa = None
        if kappa is None or not math.isfinite(kappa):
            self.unreadable = True
            return None
        try:
            value = call(self.fn, *[point[p] for p in params])
        except Exception:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            returned = abs(float(value))
        except OverflowError:
            return None
        if not math.isfinite(returned):
            return None
        return kappa, returned


def _f_arguments(cj, params) -> "list | None":
    """Intent:
        The point's coordinates f is called on where a side of the claim
        is a bare call of f on them (`f(x)`, `f(a, b)`, one name per
        parameter of `params`, in order), whose value is f's own: the
        condition number times the magnitude f returned, both read at
        those coordinates, then measures that side in its own units.
        None when no side is such a call, when two such sides call f on
        different coordinates, or when a side scales or combines f's
        value (`f(x) / 1e10`, other units) or calls f on anything but
        the coordinates themselves (`f(x / 1e10)`, another point).
    """
    import ast
    found = None
    for text in (getattr(cj, "lhs", None), getattr(cj, "rhs", None)):
        if not text:
            continue
        try:
            node = ast.parse(str(text), mode="eval").body
        except SyntaxError:
            continue
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "f"):
            continue
        if node.keywords or len(node.args) != len(params) \
                or not all(isinstance(a, ast.Name) for a in node.args):
            return None
        names = [a.id for a in node.args]
        if found is not None and found != names:
            return None
        found = names
    return found


def _declared_slack(cj) -> float:
    """Intent:
        The declared tolerance a claim's relation other than `~=` takes
        on the computation line, as a float: a point's float64 miss is
        read past it, as a `~=` miss is read past ε. 0.0 with no bare
        declared tolerance, and for `~=`, whose ε `precision_miss`
        already takes.
    """
    from ._tolerance import ToleranceKind
    declared = getattr(cj, "tolerance", None)
    if declared is None or isinstance(declared, ToleranceKind) \
            or cj.relation == "~=":
        return 0.0
    try:
        return float(declared)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def tolerance_used(cj, widest: "float | None") -> "dict | None":
    """Intent:
        The tolerance a sweep judged its points with no exact value by,
        as the `tolerance` entry of `mathema.sweep_precision`: `source`
        (`epsilon` for `~=`, `declared` for a declared tolerance on any
        other relation, `none` otherwise, where the float64 result must
        land on the relation exactly), `value` (ε, the declared
        tolerance, or 0) and `precision` (the largest float64 precision
        over those points, which a tolerance is read with). None when
        no point was measured.
    """
    from ._tolerance import ToleranceKind
    if widest is None:
        return None
    declared = getattr(cj, "tolerance", None)
    if isinstance(declared, ToleranceKind):
        return None
    if cj.relation == "~=":
        from .conjecture import DEFAULT_TOLERANCE
        value = float(declared) if declared is not None else DEFAULT_TOLERANCE
        return {"source": "epsilon", "value": value, "precision": widest}
    if declared is not None:
        return {"source": "declared", "value": float(declared),
                "precision": widest}
    return {"source": "none", "value": 0.0, "precision": widest}


def tolerance_words(cj) -> str:
    """The tolerance of `tolerance_used` in words, as a sketch names it."""
    declared = getattr(cj, "tolerance", None)
    at = "float64's precision at each point"
    if cj.relation == "~=":
        from .conjecture import DEFAULT_TOLERANCE
        if declared is None:
            return (f"ε = {_epsilon_text(DEFAULT_TOLERANCE)} (the default) "  # :draft
                    f"plus {at}")
        return f"ε = {_epsilon_text(float(declared))} (declared) plus {at}"  # :draft
    if declared is not None:
        return (f"the declared tolerance {_epsilon_text(float(declared))} "  # :draft
                f"plus {at}, on the computation line")
    return ("none: the float64 result lands on the relation at every "  # :draft
            "point")


def _default_epsilon() -> float:
    from .conjecture import DEFAULT_TOLERANCE
    return DEFAULT_TOLERANCE


def covering_epsilon(miss: float, above: "float | None" = None) -> float:
    """Intent:
        The ε a `~=` offer names for a float64 gap `miss`: the default
        1e-9 where that covers it and is above `above` (a tolerance the
        claim already has), else the least power of ten at or above the
        miss and above `above`.
    """
    default = _default_epsilon()
    if miss <= default and (above is None or default > above):
        return default
    power = math.ceil(math.log10(miss)) if miss > 0 else -9
    while 10.0 ** power < miss or (above is not None
                                   and 10.0 ** power <= above):
        power += 1
    return 10.0 ** power


def _corroborated(ok: "bool | None", why: str) -> dict:
    """The meta a float64 counterexample carries: reproduced in a child
    process (`ok` True), or not re-run, uncorroborated, with why."""
    if ok is None:
        return {NOT_REPRODUCED_KEY: why}
    return {"mathema.corroboration": "reproduced",
            "mathema.reproduced_in": "a child process"}  # :draft


def _corroborated_words(ok: "bool | None", why: str) -> str:
    """How a float64 counterexample was corroborated, as a sketch says."""
    if ok is None:
        return f"uncorroborated: {why}"  # :draft
    return "a run in a fresh child process reproduced it"  # :draft


def _gap_text(value: float) -> str:
    from .records import delta_text
    return delta_text(value)


def _epsilon_text(value: float) -> str:
    """A tolerance as a claim would write it: `1e-9`, `1e-11`, `0.5`."""
    if value > 0:
        power = round(math.log10(value))
        if 10.0 ** power == value and power < -3:
            return f"1e{power}"
    return f"{value:g}"


def _float64_at(cj, computed, point: dict,
                kappa: "_Kappa | None" = None,
                returned=None) -> "tuple | None":
    """Intent:
        `(miss, precision, words, detail)` of the float64 sides `computed` at
        `point` (`_allowance.precision_miss`): how far they miss the
        claim's relation itself; float64's precision there,
        `PRECISION_FACTOR` unit roundoffs of the value compared against
        (the claim's own side where exactly one side runs no code), plus
        the function's relative condition number times the magnitude of
        the value it returned there, where the miss needs it, a side is
        f's own value (`_f_arguments`) and `kappa` reads both; that
        precision's reading in words; and `detail`,
        the record of it (`bound`, `factor`, `magnitude`, `kappa` and
        `returned`, the last two None where not read). With
        `returned`, the claim's sides on exact values the code returned
        (`evaluate.returned_exactly`), the miss is theirs, exactly, and
        the precision 0: an exact value has no rounding to explain a
        miss. A bare tolerance the claim declares on a relation other
        than `~=` is taken off the miss (`_declared_slack`), as ε is
        for `~=`. None when there are no sides or no numbers to compare.
    """
    from ._allowance import PRECISION_FACTOR, precision_miss, reference_side
    from ._conditioning import short
    if computed is None:
        return None
    side = reference_side(cj)
    slack = _declared_slack(cj)
    if returned is not None:
        found = precision_miss(returned[0], returned[1], cj.relation,
                               cj.tolerance, side)
        if found is not None:
            return (max(0.0, found[0] - slack), 0.0,
                    "0, the code returned an exact value",
                    {"bound": 0.0, "factor": PRECISION_FACTOR,
                     "magnitude": found[2], "kappa": None,
                     "returned": None})
    found = precision_miss(computed[0], computed[1], cj.relation,
                           cj.tolerance, side)
    if found is None:
        return None
    miss, bound, magnitude = found
    miss = max(0.0, miss - slack)
    words = f"{PRECISION_FACTOR} unit roundoffs of {short(magnitude)}"
    detail = {"bound": bound, "factor": PRECISION_FACTOR,
              "magnitude": magnitude, "kappa": None, "returned": None}
    called = (_f_arguments(cj, kappa.params()) if kappa is not None
              else None)
    if miss > bound and kappa is not None and called is not None \
            and all(n in point for n in called):
        read = kappa.at({p: point[n] for p, n in
                         zip(kappa.params(), called)}, magnitude)
        if read is not None:
            k, returned = read
            again = precision_miss(computed[0], computed[1], cj.relation,
                                   cj.tolerance, side, kappa=k,
                                   returned=returned)
            if again is not None:
                miss, bound, magnitude = again
                miss = max(0.0, miss - slack)
                words = (f"{PRECISION_FACTOR} unit roundoffs of "
                         f"{short(magnitude)} plus κ ≈ {short(k)} times "
                         f"the value f returned, {short(returned)}")
                detail = {"bound": bound, "factor": PRECISION_FACTOR,
                          "magnitude": magnitude, "kappa": k,
                          "returned": returned}
    return miss, bound, words, detail


def _returned_at(evaluate, point: dict):
    """The claim's sides on exact values the code returned at `point`
    (`evaluate.returned_exactly`) under the fast wall-clock cap, or None
    where a call returns a value that is not exact."""
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    returned = getattr(evaluate, "returned_exactly", None)
    if returned is None:
        return None
    try:
        return _with_timeout(lambda: returned(point), FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None


def _rounded_miss_words(sides, reason=None) -> str:
    """Intent:
        The clause a witness at a point where a Decimal operation
        rounded, or may have rounded unseen (`reason` the
        `_decimal_rounding.UNSEEN` text), carries: the executed sides,
        and that they miss by more than the rounding can account for.
    """
    from ._decimal_rounding import UNSEEN
    shown = (f" ({sides[0]!r} vs {sides[1]!r})"
             if isinstance(sides, tuple) and len(sides) == 2 else "")
    did = "may have rounded" if reason == UNSEEN else "rounded"
    return (f", where a Decimal operation {did}{shown}, by more than "
            f"rounding of the final values to the context's precision can account for")


#: the relations whose float64 sides passing are judged by their gap
_GAP_RELATIONS = frozenset({"==", "~=", "<=", ">="})
#: the strict relations, whose float64 sides failing are judged by how
#: far they fail: `a < b` by `a - b`, `a > b` by `b - a`, `a != b` by 0
#: at float equality
_STRICT_RELATIONS = frozenset({"<", ">", "!="})
#: the relation whose violation measures a strict one's failure
_FAILED_AS = {"<": "<=", ">": ">=", "!=": "=="}


def _tolerated(cj) -> bool:
    """Whether the claim's points are judged past a tolerance: `~=`, or
    a bare tolerance the claim declares on another relation."""
    from ._tolerance import ToleranceKind
    declared = getattr(cj, "tolerance", None)
    return cj.relation == "~=" or (declared is not None and
                                   not isinstance(declared, ToleranceKind))


def _gap_and_tolerance(cj, computed) -> "tuple | None":
    """Intent:
        `(gap, tolerance)` of a claim's float64 sides: the gap between
        them (`_allowance.float_miss`, `~=` read as `abs(a - b)`, a
        strict relation as how far it fails, `_FAILED_AS`) and the
        tolerance a point may miss by before its float64 result is past
        it: ε for `~=` (the declared tolerance, else the default), a
        declared tolerance on any other relation, 0 for a strict one
        with none, else the default computation allowance there. None
        for a tolerance kind, or sides that are not numbers.
    """
    from ._allowance import float_miss, reference_side
    from ._tolerance import ToleranceKind
    declared = getattr(cj, "tolerance", None)
    if cj.relation not in _GAP_RELATIONS | _STRICT_RELATIONS \
            or computed is None or isinstance(declared, ToleranceKind):
        return None
    side = reference_side(cj)
    lv, rv = computed[0], computed[1]
    if cj.relation in _STRICT_RELATIONS:
        found = float_miss(lv, rv, _FAILED_AS[cj.relation], 0.0, 0.0, side)
        tolerance = float(declared) if declared is not None else 0.0
    elif cj.relation == "~=":
        found = float_miss(lv, rv, "==", 0.0, 0.0, side)
        tolerance = float(declared) if declared is not None \
            else _default_epsilon()
    elif declared is not None:
        found = float_miss(lv, rv, cj.relation, 0.0, 0.0, side)
        tolerance = float(declared)
    else:
        found = float_miss(lv, rv, cj.relation, None, 0.0, side)
        tolerance = found[1] if found is not None else None
    if found is None or tolerance is None:
        return None
    return found[0], tolerance


def _failure_reading(cj, evaluate, point: dict,
                     kappa: "_Kappa | None") -> "tuple | None":
    """Intent:
        How a point whose float64 sides fail the relation is read: None
        where the failure is not a gap past a tolerance (a raise, a
        value that is not a number, a claim false at the point read
        exactly), which decides it as it stands; `("exact", reading)`
        where the gap is past the tolerance by no more than float64's
        precision there (`_float64_at`) and the point's exact reading
        (`_exactly_at`) holds, which then decides it; `("rounding",
        (gap, precision, tolerance))` for such a gap at a point with no
        exact reading (`("strict", ...)` for `!=`, whose float equality
        is always such a gap, and for `<` and `>` with no tolerance);
        `("tolerated", None)` for `<` or `>` within a tolerance it
        declares, read as ε; and `("computed", (gap, precision,
        tolerance), reading)` for a gap past the tolerance and that
        precision, or an infinity or NaN from finite inputs, a
        counterexample once a child process reproduces the same values,
        with the point's exact reading beside it.
    """
    computed = evaluate.sides()
    if computed is None or evaluate.no_value():
        return None
    from_finite = _non_finite(computed) and not _non_finite((point,))
    if cj.relation == "!=" and (_holds_float(computed[0])
                                or _holds_float(computed[1])):
        # `!=` fails only where its sides are equal in float64, which
        # rounding can make of distinct values: only the exact reading
        # decides it, and where that holds an infinity or a NaN from
        # finite inputs is the computation line's
        reading = _exactly_at(cj, evaluate, point)
        if reading[1] is not None and (_holds_float(reading[1][0])
                                       or _holds_float(reading[1][1])):
            # sides that still hold a binary float were not read exactly
            reading = (None, None)
        if reading[0] is False:
            return None
        if reading[0] is True:
            if from_finite:
                return "computed", (math.inf, 0.0, _declared_slack(cj)), reading
            return "exact", reading
        measured = (_float64_at(cj, computed, point, kappa)
                    if not from_finite else None)
        return "strict", (0.0, measured[1] if measured else 0.0,
                          _declared_slack(cj))
    if from_finite:
        # an infinity or a NaN from finite inputs, on any kind of side:
        # the exact reading first, then a run in a child process giving
        # the same values
        reading = _exactly_at(cj, evaluate, point)
        if reading[0] is False:
            return None
        return "computed", (math.inf, 0.0, _declared_slack(cj)), reading
    found = _gap_and_tolerance(cj, computed)
    if found is None:
        return None
    measured = _float64_at(cj, computed, point, kappa)
    if measured is None:
        return None
    reading = _exactly_at(cj, evaluate, point)
    if reading[0] is False:
        return None
    gap, tolerance = found
    bound = measured[1]
    if cj.relation in ("<", ">") and _tolerated(cj) and gap <= tolerance:
        # a declared tolerance on a strict ordering is read as ε
        return ("exact", reading) if reading[0] is True else ("tolerated", None)
    if gap <= tolerance + bound or cj.relation == "!=":
        if reading[0] is True:
            return "exact", reading
        strict = cj.relation == "!=" or (cj.relation in ("<", ">")
                                         and not _tolerated(cj))
        return ("strict" if strict else "rounding"), (gap, bound, tolerance)
    return "computed", (gap, bound, tolerance), reading


def _holds_float(value, seen: "set | None" = None) -> bool:
    """Whether a claim side is, or holds, a binary float: a float, a
    complex, or any mapping (by its keys and values) or collection other
    than text with one inside, at any depth, each container read once;
    the sides whose float64 equality rounding can make of distinct
    values. An object with an equality of its own (a dataclass, any
    other object) is read by that equality, not looked inside."""
    import collections.abc
    import numbers
    from .probing import plain_value
    try:
        value = plain_value(value)
    except Exception:
        return False
    if hasattr(value, "dtype") and hasattr(value, "tolist"):
        kind = getattr(value.dtype, "kind", "")
        if kind in ("f", "c"):
            return True
        value = value.tolist()
    if isinstance(value, (str, bytes, bytearray)):
        return False
    if isinstance(value, (collections.abc.Mapping, collections.abc.Collection)):
        seen = set() if seen is None else seen
        if id(value) in seen:
            return False
        seen.add(id(value))
        try:
            if isinstance(value, collections.abc.Mapping):
                return any(_holds_float(k, seen) or _holds_float(v, seen)
                           for k, v in value.items())
            return any(_holds_float(v, seen) for v in value)
        except Exception:
            return False
    if isinstance(value, bool):
        return False
    return isinstance(value, (float, complex)) or (
        isinstance(value, numbers.Real) and not isinstance(value, numbers.Rational)
        and type(value).__module__.startswith("numpy"))


def _non_finite(values) -> bool:
    """Whether any of `values` (sides or a point's coordinates, numbers
    or nested lists or arrays of them) holds an infinity or a NaN."""
    from .probing import holds_inf, holds_nan, plain_value
    for value in values:
        if isinstance(value, dict):
            if _non_finite(tuple(value.values())):
                return True
            continue
        try:
            plain = plain_value(value)
            if holds_nan(plain) or holds_inf(plain):
                return True
        except Exception:
            continue
    return False


def _computation_witness(cj, facts, names: list, point: dict, evaluate,
                         gap: float, tolerance: float, bound: float) -> dict:
    """Intent:
        The `COMPUTATION_WITNESS` record of a point where the claim
        holds read exactly and its float64 computation fails it past
        the tolerance and float64's precision there: the point, the
        counterexample as a falsified sweep names it, the gap, the
        tolerance and the precision.
    """
    from .gates import _fmt_point
    literal = _literal_arguments(cj, facts.params, names)
    shown_point, shown_names = {**point, **literal}, [*names, *literal]
    return {"at": _fmt_point(shown_point, shown_names),
            "counterexample": _witness_at(shown_point, shown_names,
                                          evaluate.sides(),
                                          evaluate.no_value()),
            "gap": gap, "tolerance": tolerance, "precision": bound}


def _witnessed(found: dict) -> dict:
    """`{COMPUTATION_WITNESS: found}`, or nothing when no point was."""
    return {COMPUTATION_WITNESS: dict(found)} if found else {}


#: the reason a point `_failure_reading` holds back leaves the sweep
#: unknown, by the kind of reading
_HELD_AS = {"rounding": WITHIN_ROUNDING, "strict": STRICT_ROUNDING,
            "computed": NOT_REPRODUCED}


def _pass_reading(cj, computed, measured) -> "tuple | None":
    """Intent:
        How a point with no exact value whose float64 sides passed is
        read, from its `_float64_at` measure: None where it proves
        (no miss, a strict ordering or `!=`, a tolerance kind, or
        nothing measured); `(NONZERO_MISS, (gap, precision, None))` for
        any miss of a relation with no tolerance; and, past a tolerance
        (`_tolerated`), `(WITHIN_ROUNDING, ...)` by no more than
        float64's precision there, `("computed", ...)` by more.
    """
    if measured is None or cj.relation not in _GAP_RELATIONS:
        return None
    miss, bound = measured[0], measured[1]
    if miss <= 0:
        return None
    if not _tolerated(cj):
        return NONZERO_MISS, (miss, bound, None)
    found = _gap_and_tolerance(cj, computed)
    if found is None:
        return None
    gap, tolerance = found
    return (WITHIN_ROUNDING if miss <= bound else "computed"), \
        (gap, bound, tolerance)


def _original_function(fn):
    """`fn` with mathema's own call wrappers (`runtime_types.calling`)
    taken off: the function a child process imports."""
    from ._exits import _ExitsAsRaise
    from .runtime_types import _Realising
    while isinstance(fn, (_ExitsAsRaise, _Realising)):
        inner = getattr(fn, "__wrapped__", None) or getattr(fn, "_fn", None)
        if inner is None:
            break
        fn = inner
    return fn


def _reproduced(cj, fn, domain: dict, assumption, point: dict,
                computed, ground: bool = False) -> "tuple[bool | None, str]":
    """Intent:
        Whether a run of the call at `point` in a fresh child process
        (`_contained.reproduce_gap`) gives the same float64 sides as
        `computed`, so the same gap: `(True, "")`; `(None, why)` when no
        child can import the function (`_contained.not_importable`), the
        counterexample then standing uncorroborated; `(False, why)` when
        a child ran it and its sides differ, or it could not be run for
        another reason.
    """
    from . import _contained
    from .records import delta_text
    if getattr(cj, "funcs", None):
        return False, "the claim binds other functions, which a child " \
                      "process is not given"  # :draft
    original = _original_function(fn)
    why = _contained.not_importable(original)
    if why is not None:
        return None, f"not re-run in a fresh process: {why}"  # :draft
    seen = _contained.reproduce_gap(original, cj, domain, list(assumption or []),
                                    point, ground)
    if "failed" in seen:
        return False, seen["failed"]
    if seen.get("identity") != _contained.object_identity(original):
        # the child ran another object under the import path
        return None, ("not re-run in a fresh process: its module now "  # :draft
                      "holds another object under that name")
    given = seen.get("sides")
    if computed is None or given is None:
        return False, "the child's run gave no values to compare"  # :draft
    if list(given) != [_contained.side_text(v) for v in computed[:2]]:
        gap = seen.get("gap")
        return False, ("the child's run gave other values"  # :draft
                       + (f", a gap of {delta_text(gap)}" if gap is not None
                          else ""))
    return True, ""


def _call_words(fn, facts, point: dict) -> str:
    """The call at a point as written, `lib(2)`, each argument by its
    parameter's order."""
    from .probing import _fmt_coordinate, _fmt_value

    def shown(v):
        return _fmt_coordinate(v) if isinstance(v, float) else _fmt_value(v)
    name = getattr(facts, "name", None) or getattr(fn, "__name__", "f")
    args = [shown(point[p]) for p in facts.params if p in point]
    return f"{name}({', '.join(args)})"


def _exact_text(value) -> str:
    """An exact value as text: an integer or a ratio (`1/2`), a list
    of them in brackets, a bool as itself."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_exact_text(v) for v in value) + "]"
    return str(value)


def _exact_witness_words(at: str, sides, computed) -> dict:
    """Intent:
        The record of a point where the claim is false in exact
        arithmetic: `at` (the point), `reading` (`mathematics`: the
        function run on the point's exact values), `exact` (the two
        sides exactly, `20000001/40000000 vs 1/2`) and `computed` (the
        two sides the float computation gave there).
    """
    from .probing import _fmt_coordinate, _fmt_value

    def shown(v):
        # every digit a float holds: the two sides may differ in the
        # last of them
        return _fmt_coordinate(v) if isinstance(v, float) else _fmt_value(v)
    left, right = computed if computed is not None else (None, None)
    return {"at": at, "reading": "mathematics",
            "exact": f"{_exact_text(sides[0])} vs {_exact_text(sides[1])}",
            "computed": f"{shown(left)} vs {shown(right)}"}


def _inexact_words(inexact: list, names: list) -> str:
    """Where the claim could not be decided exactly, in words: `at x =
    1 the function's value cannot be computed exactly`, with a count of
    the other such points."""
    from .gates import _fmt_point
    first = _fmt_point(inexact[0], names)
    others = len(inexact) - 1
    more = ("" if others == 0 else
            f" (nor at {others} other point{'s' if others != 1 else ''})")
    return f"at {first} the claim's value cannot be computed exactly{more}"


def _exact_lhs(code, point: dict, fn, bound: dict):
    """Intent:
        The membership claim's left side at `point` in exact arithmetic:
        the point's coordinates read as written, f and the claim's bound
        functions run on those exact values, under the fast wall-clock
        cap. None when the value is not exact there or the cap fires.
    """
    from ._exact_side import exact_sides
    from ._exact_body import exact_callee
    from ._math_vocab import MATH_CONSTANTS
    from ._timeout import FAST_TIMEOUT_SECONDS, _with_timeout
    from .conjecture import _SAFE_FUNCS
    from .gates import _written_exactly
    computed = {**_SAFE_FUNCS, **MATH_CONSTANTS, **bound, **point}
    env = {**_SAFE_FUNCS, **MATH_CONSTANTS, **bound,
           **{n: _written_exactly(v) for n, v in point.items()}}
    # each body read exactly; a body the reading cannot follow
    # faithfully refuses the point
    callees = {"f": exact_callee(fn),
               **{n: exact_callee(v) for n, v in bound.items()}}
    try:
        sides = _with_timeout(
            lambda: exact_sides(code, None, env, callees,
                                exact_calls=True, opaque_results=True,
                                computed_env=computed),
            FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return None
    return None if sides is None else sides[0]


def _exact_member(value, bound) -> "bool | None":
    """Intent:
        Whether the exact `value` (an int or Fraction, or a nested list
        of them for a space) is a member of the domain `bound`, each
        listed member and interval end read as written: a finite set
        by equality, an interval by its ends, a `Z` or `N` type by
        integrality (and sign), an excluded value never. None when the
        membership cannot be decided exactly (a value that is not a
        real number, a complex, language or string domain, a piece that
        is not a set or an interval).
    """
    import dataclasses
    import math
    from fractions import Fraction

    from ._exact_witness import Undecided, in_bound
    from .domain import _as_domain, _sentinel_piece
    dom = _as_domain(bound)
    if dom.dims:
        leaves: list = []

        def collect(v):
            if isinstance(v, (list, tuple)):
                for u in v:
                    collect(u)
            else:
                leaves.append(v)
        collect(value)
        element = dataclasses.replace(dom, dims=())
        said = [_exact_member(v, element) for v in leaves]
        return None if any(s is None for s in said) else all(said)
    if dom.base_type not in ("R", "Z", "N"):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        return None
    q = Fraction(value)

    def written(m):
        if isinstance(m, bool) or not isinstance(m, (int, float)):
            return None
        if isinstance(m, float):
            return Fraction(repr(m)) if math.isfinite(m) else None
        return Fraction(m)
    if any(written(m) == q for m in dom.excluded):
        return False
    if dom.base_type in ("Z", "N") and q.denominator != 1:
        return False
    if dom.base_type == "N" and q < 0:
        return False
    if not dom.pieces:
        return True
    pieces = [p for p in dom.pieces if not _sentinel_piece(p)]
    if not pieces:
        return None
    for piece in pieces:
        if isinstance(piece, frozenset):
            if any(isinstance(m, complex) for m in piece):
                return None
            if any(written(m) == q for m in piece):
                return True
        elif isinstance(piece, tuple) and len(piece) == 2:
            try:
                if in_bound(q, piece):
                    return True
            except Undecided:
                return None
        else:
            return None
    return False


def _membership_proof(cj, fn, facts, cj_domain, bound_funcs, budget: int,
                      resolution: "dict | None"):
    """Intent:
        The sweep of a membership claim (`f(x) in {missing}`) over a
        finite domain: the value at every point is tested against the
        right-hand side, a missing value by its kind, a number by its
        float value and then by its exact value (`_exact_lhs`,
        `_exact_member`). `proven` when each point agrees with the
        relation exactly, `disproven` at the first that does not in
        floats, or else at the first whose exact value answers the
        other way (`mathema.exact_witness`); `undecided` with
        `mathema.sweep_holds` and `mathema.sweep_inexact` when the
        floats agree but some value has no exact reading; None when the
        domain is not finite or a point's value cannot be computed.
    """
    from .conjecture import _SAFE_FUNCS, _membership_member
    from ._math_vocab import MATH_CONSTANTS
    from .gates import _fmt_point
    names = [p for p in facts.params if p in cj_domain]
    if not names or any(p not in cj_domain for p in facts.params):
        return None
    grid = _sweep_grid(names, cj_domain, budget, resolution)
    if grid is None:
        return None
    try:
        code = compile(cj.lhs, "<membership>", "eval")
    except SyntaxError:
        return None
    from .probing import holds_nan
    wanted = cj.relation == "in"
    checked = 0
    # the points whose value could not be computed exactly, and the
    # first point whose exact value answers the membership the other
    # way from its float value
    inexact: list = []
    exact_miss = None
    # a float value is a member by exact equality: the floats miss by
    # nothing, under no allowance
    precision = _Precision()
    executed, f_call = ExecutedMissing(), LastCall()
    from .probing import parameter_defaults
    f_call.defaults = parameter_defaults(fn)
    recorded = f_call.wrap(fn)
    bound = dict(bound_funcs or {})
    for combo in itertools.product(*(grid[n] for n in names)):
        point = dict(zip(names, combo))
        env = {**_SAFE_FUNCS, **MATH_CONSTANTS, **bound,
               "f": recorded, **point}
        where = _fmt_point(point, names)
        try:
            value = eval(code, {"__builtins__": {}}, env)
        except Exception:
            f_call.record(executed, point)
            raised = _raised_at(fn, facts, point)
            if raised is None:
                return None
            return ProofResult(
                "disproven", sketch=f"at {where} the function raised {raised}",
                counterexample=f"{where}: raised {raised}", witness=dict(point),
                meta=with_executed({"mathema.derive_route": "brute_force",
                                    **_tried(grid),
                                    "mathema.witness_executed": True}, executed))
        f_call.record(executed, point)
        if _membership_member(value, cj.rhs_bound) != wanted:
            return ProofResult(
                "disproven",
                sketch=f"at {where} the value {value!r} is "
                       f"{'not ' if wanted else ''}in {cj.rhs}",
                counterexample=f"{where}: {value!r} is "
                               f"{'not ' if wanted else ''}in {cj.rhs}",
                witness=dict(point),
                meta=with_executed({"mathema.derive_route": "brute_force",
                                    **_tried(grid),
                                    "mathema.witness_executed": True}, executed))
        checked += 1
        last = point
        if holds_nan(value):
            # a missing value is tested by its kind, which is exact
            continue
        if not holds_number(value):
            # a value that is not a number is a member by its own
            # equality, kept when the body read exactly reaches the
            # same value
            exact = _exact_lhs(code, point, fn, bound)
            if exact is None or exact != value:
                inexact.append(point)
            continue
        precision.add((0.0, 0.0), where)
        # the float value agrees; the claim is decided at the point's
        # exact value
        exact = _exact_lhs(code, point, fn, bound)
        member = None if exact is None else _exact_member(exact, cj.rhs_bound)
        if member is None:
            inexact.append(point)
        elif member != wanted and exact_miss is None:
            exact_miss = (point, exact, value)
    if checked == 0:
        return None
    is_in = _membership_words(cj.rhs, wanted)
    if exact_miss is not None:
        point, exact, value = exact_miss
        where = _fmt_point(point, names)
        exact_is = (f"{_exact_text(exact)} is {'not ' if wanted else ''}"
                    f"in {cj.rhs}")
        return ProofResult(
            "disproven",
            sketch=(f"at {where} the value is {_exact_text(exact)} in exact "
                    f"arithmetic, which is {'not ' if wanted else ''}in "
                    f"{cj.rhs}; the float computation's value {value!r} "
                    f"{is_in}"),
            counterexample=(f"{where}: {value!r} {is_in} in float, but "
                            f"false here in exact arithmetic ({exact_is})"),
            witness=dict(point),
            meta=with_executed({"mathema.derive_route": "brute_force",
                                **_tried(grid),
                                "mathema.witness_executed": True,
                                "mathema.exact_witness": {
                                    "at": where, "reading": "mathematics",
                                    "exact": exact_is,
                                    "computed": f"{value!r} {is_in}",
                                    "computation":
                                        "holds within its allowance"}},
                               executed))
    if inexact:
        # every point ran and the float value is a member at each; a
        # point with no exact value caps the proof at float64
        scope = _Scope(cj, names)
        return ProofResult(
            "proven",
            sketch=precision.capped_words(
                scope.ran(checked), _fmt_point(inexact[0], names),
                _call_words(fn, facts, inexact[0])),
            quantifier=scope.quantifier(names, checked),
            meta=with_executed({"mathema.derive_route":
                                    "brute_force:within_float64",
                                **_tried(grid),
                                "mathema.sweep_inexact": {
                                    "points": len(inexact),
                                    "first": _fmt_point(inexact[0], names)},
                                **precision.meta()},
                               executed))
    return ProofResult(
        "proven",
        sketch=(f"at the only point, {_point_words(last)}, f({names[0]}) {is_in}"
                if checked == 1 and len(names) == 1 else
                f"{_Scope(cj, names).has(checked)}, and at every one "
                f"the value {is_in}"),
        quantifier=_Scope(cj, names).quantifier(names, checked),
        meta=with_executed({"mathema.derive_route": "brute_force", **_tried(grid)},
                           executed))


def _raises_proof(cj, fn, facts, cj_domain, bound_funcs, budget: int,
                  resolution: "dict | None"):
    """Intent:
        The sweep of a `raises(...)` claim over a finite domain: every
        point must make the function raise (the stated exception, when
        one is named). `proven` when each does, `disproven` at the first
        point where the call returns or raises another exception, None
        when the domain is not finite or a point's call fails before
        reaching the function.
    """
    from .conjecture import _SAFE_FUNCS, _resolve_exception_type
    from ._math_vocab import MATH_CONSTANTS
    from .gates import _fmt_point
    names = [p for p in facts.params if p in cj_domain]
    if not names or any(p not in cj_domain for p in facts.params):
        return None
    grid = _sweep_grid(names, cj_domain, budget, resolution)
    if grid is None:
        return None
    wanted = _resolve_exception_type(cj.rhs, fn) if cj.rhs else None
    if cj.rhs and wanted is None:
        return None
    try:
        code = compile(cj.lhs, "<raises>", "eval")
    except SyntaxError:
        return None
    checked = 0
    executed, f_call = ExecutedMissing(), LastCall()
    from .probing import parameter_defaults
    f_call.defaults = parameter_defaults(fn)
    bound = dict(bound_funcs or {})
    for combo in itertools.product(*(grid[n] for n in names)):
        point = dict(zip(names, combo))
        raised: list = []

        def tagged(*args, **kwargs):
            try:
                return call(fn, *args, **kwargs)
            except Exception as e:
                raised.append(e)
                raise

        env = {**_SAFE_FUNCS, **MATH_CONSTANTS, **bound,
               "f": f_call.wrap(tagged), **point}
        where = _fmt_point(point, names)
        try:
            value = eval(code, {"__builtins__": {}}, env)
        except Exception:
            f_call.record(executed, point)
            if not raised:
                return None
            if wanted is not None and not isinstance(raised[0], wanted):
                return ProofResult(
                    "disproven",
                    sketch=f"at {where} the call raised "
                           f"{exception_name(raised[0])}, not {cj.rhs}",
                    counterexample=f"{where}: raised "
                                   f"{exception_name(raised[0])}, claimed {cj.rhs}",
                    witness=dict(point),
                    meta=with_executed({"mathema.derive_route": "brute_force",
                                        **_tried(grid)}, executed))
            checked += 1
            last = point
            continue
        f_call.record(executed, point)
        return ProofResult(
            "disproven",
            sketch=f"at {where} the call returned {value!r} instead of raising",
            counterexample=f"{where}: returned {value!r} instead of raising",
            witness=dict(point),
            meta=with_executed({"mathema.derive_route": "brute_force",
                                **_tried(grid)}, executed))
    if checked == 0:
        return None
    return ProofResult(
        "proven",
        sketch=(f"the only point, {_point_words(last)}, raises"
                if checked == 1 else
                f"{_Scope(cj, names).has(checked)}, and the call "
                f"raises at every one"),
        quantifier=_Scope(cj, names).quantifier(names, checked),
        meta=with_executed({"mathema.derive_route": "brute_force", **_tried(grid)},
                           executed))


def _premise_no_value_words(part: str, at: str, held) -> str:  # :draft
    """The words for a point where the premise part `part` has no value
    and the claim, by `held`, fails (False) or cannot be read (None)."""
    how = "fails" if held is False else "cannot be read"
    return (f"the premise part {part} has no value at {at}, where the "
            f"claim {how}, so the point is undecided: the premise neither "
            f"admits nor excludes it")


def brute_force_proof(cj, fn, facts, cj_domain, bound_funcs, assumption=(),
                      budget: int | None = None,
                      resolution: "dict | None" = None):
    """Intent:
        A `ProofResult` for a claim whose declared domain is finite and
        small enough to visit entirely, or `None` when the claim is not
        a candidate for this route at all.

        `proven` when every admitted point satisfies the claim exactly:
        the float evaluation agrees there, and so does the claim decided
        in exact arithmetic (`_exactly_at`: the point read as written,
        the function run on its exact values), unless neither side holds
        a number. `disproven` with the witnessing point when one is
        false in exact arithmetic (`mathema.exact_witness` records it
        where the float computation agrees), or when the float
        evaluation fails at one other than by a gap past a tolerance (a
        raise, a value that is not a number, a strict ordering). A
        float64 gap past the tolerance (`_gap_and_tolerance`) by no
        more than float64's precision there leaves the point to its
        exact reading where it has one; a gap past both is a
        counterexample only once a run of the call in a fresh child
        process reproduces it (`_reproduced`). At a point with no exact
        value the float64 result proves the point where it lands on a
        relation with no tolerance exactly, or within ε for `~=` and a
        declared tolerance (`_pass_reading`). `undecided` with
        `BEYOND_PRECISION` when some point is held back: a miss of a
        relation with no tolerance, a gap past the tolerance by no more
        than float64's precision, or a gap past both that no child
        process reproduced. Every point decided, some with no exact
        value, is `proven` on `brute_force:within_float64`.

    Raises:
        Nothing. A claim this route cannot decide comes back `None` and
        the caller carries on with the symbolic routes.

    Notes:
        Declines, each for its own reason:

        - `facts.is_pure is not True`, or the strict examination
          (`_examine.examine`) of the body and every project function it
          reaches finds a write, a hidden input, an order-sensitive
          reduction or anything it cannot read. Note the spelling: `None` means
          purity could not be established, which is not the same as
          pure, and treating it as pure would rest a proof on an
          unexamined function.
        - any parameter whose domain is not finite, or a grid over
          `budget` (`_sweep_grid`).
        - `gates._point_evaluator` declining, which it does for a
          sequence parameter, a non-value relation, or a law it cannot
          compile.
        - any admitted point the evaluator cannot decide. One such
          point means the sweep is incomplete, and an incomplete sweep
          is not a proof of anything.

        A point the domain admits at which the function RAISES is a
        falsification, not a decline: a value claim is a claim that the
        function returns a value there. That is the pedantic-verdict
        rule the rest of the engine follows, and the point evaluator
        already reports such a point as a genuine counterexample.
    """
    if facts.is_pure is not True:
        return None
    # a counterexample the sweep executes falsifies though a callee is
    # unreadable; only a clean sweep's proof needs the strict
    # examination to find nothing. A detected write or hidden read
    # declines the sweep: there a point's result depends on the calls
    # before it
    unexamined = _examination_obstacle(fn)
    if unexamined is _STATEFUL:
        return None
    # read at call time, not bound as a default, so the budget stays one
    # knob rather than a value frozen when this module was imported
    budget = BRUTE_FORCE_POINT_BUDGET if budget is None else budget
    if unexamined is not None and (
            cj.relation == "raises" or (cj.relation in ("in", "not in") and
                                        getattr(cj, "rhs_bound", None) is not None)):
        return None
    if cj.relation == "raises":
        return None if assumption else _raises_proof(
            cj, fn, facts, cj_domain, bound_funcs, budget, resolution)
    if cj.relation in ("in", "not in") and getattr(cj, "rhs_bound", None) is not None:
        return None if assumption else _membership_proof(
            cj, fn, facts, cj_domain, bound_funcs, budget, resolution)
    from .gates import _fmt_point, _point_evaluator
    deps = _point_evaluator(cj, fn, facts, cj_domain, bound_funcs, assumption)
    if deps is None:
        return None
    names = list(deps["names"])
    grid = _sweep_grid(names, cj_domain, budget, resolution)
    if grid is None:
        return None
    grid, no_value = _within_path_bindings(grid, cj_domain)
    outside = (f"; {no_value} member{'s' if no_value != 1 else ''} outside "
               f"the binding: the path has no value" if no_value else "")
    counted = {"mathema.path_no_value": no_value} if no_value else {}
    evaluate, admits = deps["evaluate"], deps["admits"]

    started = _sweep_clock()
    plan = _sweep_plan(cj, fn, facts, names, grid, deps)

    def points_to_run():
        # every point of the grid, unless the sweep runs past its first
        # failsafe, when it turns to the discontinuities and a sample
        nonlocal plan
        if plan is None:
            for combo in itertools.product(*(grid[n] for n in names)):
                if _sweep_clock() - started > _failsafe_seconds(0.6):
                    plan = _partial_plan(cj, fn, facts, [
                        pt for pt in (dict(zip(names, c)) for c in
                                      itertools.product(*(grid[n] for n in names)))
                        if admits(pt)])
                    break
                yield dict(zip(names, combo))
        if plan is not None:
            yield from plan.points
    # a literal the claim fills a parameter with names the point too
    literal_args = _literal_arguments(cj, facts.params, names)

    def _where(point: dict) -> str:
        return _fmt_point({**point, **literal_args}, [*names, *literal_args])
    checked = 0
    total = 0
    judged: list = []
    # the points the claim could not be decided at exactly, and the
    # first point it is false at exactly while the float computation
    # agrees within its allowance
    inexact: list = []
    exact_miss = None
    # the points not counted for their Decimal arithmetic, with why
    # (`_decimal_rounding.ROUNDED`)
    rounded: list = []
    # the points an ordering fails at for want of elements, with the
    # sides there, and the first point it fails at otherwise
    empty_failures: list = []
    other_failure = None
    # how far the floats missed over the points compared
    precision = _Precision()
    kappa = _Kappa(cj, fn, facts)
    # the first point the claim holds at read exactly while its float64
    # computation fails it, reproduced in a child process
    computation_failure: dict = {}
    for point in points_to_run():
        if plan is not None and checked and \
                _sweep_clock() - started > _failsafe_seconds(0.85):
            # the second failsafe: the record says what ran before it
            plan.coverage.stopped = True
            break
        if not admits(point):
            part = getattr(admits, "premise_no_value", lambda: None)()
            if part is None:
                # outside the region the claim covers (an exclusion, or a
                # premise this point fails), so it is not ours to decide
                continue
            # a premise part with no value here neither admits nor
            # excludes the point: it passes where the claim holds, and
            # is undecided where the claim fails or cannot be read
            held = evaluate(point)
            if held is not True:
                return ProofResult(
                    "undecided",
                    sketch=_premise_no_value_words(part, _where(point), held),
                    meta={"mathema.derive_route": "brute_force",
                          "mathema.premise_no_value": {
                              "part": part, "at": _where(point)}})
        # the premise part that could not compare its values here, if
        # one did: the point is judged by the claim
        cannot_apply = getattr(admits, "premise_cannot_apply",
                               lambda: None)()
        total += 1
        verdict = evaluate(point)
        if verdict is None and evaluate.learned_decimal():
            # its Decimal came from a run not read, and every run from
            # here on is: the point is run again, read
            verdict = evaluate(point)
        executed = executed_missing(deps)
        if verdict is None and executed is not None and executed.last_classified:
            # a raise or a missing output at a missing input: classified
            # into the executed, not judged
            continue
        if verdict is None and evaluate.decimal_rounded():
            # neither read exactly nor a float64 value: not counted
            rounded.append((point, evaluate.decimal_rounded()))
            continue
        if verdict is None:
            return None
        if verdict is False and _orders_no_elements(cj, evaluate.sides()):
            if not empty_failures:
                _corrections.record_miss(evaluate.sides(), point)
            empty_failures.append((point, evaluate.sides()))
            continue
        # the point's exact reading, once taken
        reading = None
        # the meta a counterexample a child process reproduced carries
        reproduced: dict = {}
        failure = (_failure_reading(cj, evaluate, point, kappa)
                   if verdict is False and not empty_failures else None)
        if failure is not None:
            kind, found = failure[0], failure[1]
            if kind == "exact":
                # past the tolerance by no more than the float run's
                # rounding explains, and true read exactly: the exact
                # reading decides the point
                verdict, reading = True, found
            elif kind == "tolerated":
                # a strict ordering met within the tolerance it declares
                verdict = True
            else:
                gap, bound, tolerance = found
                ok, why = ((False, "") if kind != "computed" else
                           _reproduced(cj, fn, cj_domain, assumption, point,
                                       evaluate.sides()))
                if ok is False:
                    checked += 1
                    precision.hold_back(_HELD_AS[kind], gap, bound,
                                        _where(point), tolerance,
                                        why)
                    continue
                if failure[2][0] is True:
                    # true read exactly and failed by the float64 run past
                    # its rounding: the mathematics line decides the
                    # point, and the computation line has its witness
                    if not computation_failure:
                        computation_failure.update(_computation_witness(
                            cj, facts, names, point, evaluate, gap,
                            tolerance, bound))
                        if ok is None:
                            computation_failure["not_reproduced"] = why
                    verdict, reading = True, failure[2]
                else:
                    reproduced = _corroborated(ok, why)
        if verdict is False and empty_failures:
            other_failure = point
            break
        if verdict is False:
            raised = _raised_at(fn, facts, point)
            also: dict = ({"mathema.exact_witness": {
                **exact_miss[2], "computation":
                    f"fails at {_where(point)}"}}
                    if exact_miss is not None else {})
            if evaluate.sides() is not None:
                _corrections.record_miss(evaluate.sides(), point)
            literal = _literal_arguments(cj, facts.params, names)
            shown_point, shown_names = {**point, **literal}, [*names, *literal]
            from .conjecture import cannot_apply_words
            return ProofResult(
                "disproven",
                sketch=f"the claim fails at {_fmt_point(shown_point, shown_names)}"
                       + (f", where the function raised {raised}" if raised else "")
                       + (_rounded_miss_words(evaluate.sides(),
                                              evaluate.decimal_rounded())
                          if evaluate.decimal_rounded() else "")
                       + (", found by checking every point of a finite domain"
                          if plan is None else
                          f", found among the points run "
                          f"{plan.coverage.words(checked + 1)}")
                       + (f"; {cannot_apply_words(cannot_apply[0], _where(point), cannot_apply[1])}"
                          if cannot_apply else ""),
                counterexample=_witness_at(shown_point, shown_names, evaluate.sides(),
                                           evaluate.no_value()),
                witness=dict(point),
                # the witness is a call of the real function at a point
                # the domain admits: an executed witness, which the
                # corroboration gate keeps as it is
                meta=with_executed(
                    {"mathema.derive_route": "brute_force",
                     "mathema.witness_executed": True, **_tried(grid),
                     **counted, **also, **reproduced,
                     # a value a listed sentinel stands for is only
                     # reproduced by calling with that same value
                     **({"mathema.witness_executed": True}
                        if _lists_a_sentinel(cj_domain, names)
                        or unexamined is not None else {})},
                    executed_missing(deps)))
        checked += 1
        judged.append(point)
        precision.add(evaluate.last_precision(),
                      lambda: _where(point))
        computed = evaluate.sides()
        # sides with no number in them (a string, a bool, a missing
        # value) are decided exactly too: the body read exactly may have
        # reached them through a decision it does not take
        said, sides = reading or _exactly_at(cj, evaluate, point)
        if said is None:
            inexact.append(point)
            measured = _float64_at(cj, computed, point, kappa,
                                   _returned_at(evaluate, point))
            precision.inexact(measured, lambda: _where(point))
            band = _pass_reading(cj, computed, measured)
            if band is not None and band[0] == "computed":
                gap, bound, tolerance = band[1]
                ok, why = _reproduced(cj, fn, cj_domain, assumption, point,
                                      computed)
                if ok is not False:
                    if computed is not None:
                        _corrections.record_miss(computed, point)
                    literal = _literal_arguments(cj, facts.params, names)
                    shown_point = {**point, **literal}
                    shown_names = [*names, *literal]
                    return ProofResult(
                        "disproven",
                        sketch=(f"the claim fails at "
                                f"{_fmt_point(shown_point, shown_names)}: "  # :draft
                                f"the float64 gap of {_gap_text(gap)} is past "
                                f"the tolerance {_epsilon_text(tolerance)} and "
                                f"float64's precision there, "
                                f"{_corroborated_words(ok, why)}, "
                                f"found by checking every point of a finite "
                                f"domain"),
                        counterexample=_witness_at(shown_point, shown_names,
                                                   computed,
                                                   evaluate.no_value()),
                        witness=dict(point),
                        meta=with_executed(
                            {"mathema.derive_route": "brute_force",
                             "mathema.witness_executed": True,
                             **_corroborated(ok, why),
                             **_tried(grid), **counted},
                            executed_missing(deps)))
                precision.hold_back(NOT_REPRODUCED, gap, bound,
                                    _where(point), tolerance, why)
            elif band is not None:
                gap, bound, tolerance = band[1]
                precision.hold_back(band[0], gap, bound,
                                    _where(point), tolerance)
        elif said is False and exact_miss is None:
            exact_miss = (point, sides, _exact_witness_words(
                _where(point), sides, evaluate.sides()))
    if empty_failures:
        return _empty_ordering_disproof(cj, empty_failures, other_failure,
                                        judged, exact_miss, names, plan,
                                        checked, grid, counted, deps)
    if exact_miss is not None:
        point, _sides, witness = exact_miss
        where = ("found by checking every point of a finite domain"
                 if plan is None else
                 f"found among the points run {plan.coverage.words(checked)}")
        return ProofResult(
            "disproven",
            sketch=(f"the claim is false at {witness['at']} in exact "
                    f"arithmetic ({witness['exact']}), {where}; the float "
                    f"computation agrees at every point run, within its "
                    f"allowance"),
            counterexample=(f"{witness['at']}: {witness['computed']}, within "
                            f"the float tolerance but false here in exact "
                            f"arithmetic ({witness['exact']})"),
            witness=dict(point),
            meta=with_executed(
                {"mathema.derive_route": "brute_force",
                 "mathema.witness_executed": True, **_tried(grid),
                 **counted,
                 "mathema.exact_witness": {
                     **witness, "computation": "holds within its allowance"}},
                executed_missing(deps)))
    if rounded:
        n = len(rounded)
        first, reason = rounded[0]
        return ProofResult(
            "undecided",
            sketch=(f"{reason} at {n} point{'s' if n != 1 else ''}, first "
                    f"at {_fmt_point(first, names)}, so "
                    f"{'they are' if n != 1 else 'it is'} not counted and "
                    f"the sweep decides nothing"),
            meta=with_executed({"mathema.derive_route": "brute_force",
                                **_tried(grid), **counted},
                               executed_missing(deps)))
    if checked == 0:
        # every point was excluded: nothing was actually verified, and a
        # clean pass over no points proves nothing while looking like a
        # proof
        return None
    if plan is not None:
        # part of the domain ran: no proof, and the record says how much
        return ProofResult(
            "undecided",
            sketch=f"the domain sweep ran part of the domain "
                   f"{plan.coverage.words(checked)}",
            meta={"mathema.sweep_partial": plan.coverage.words(checked)})
    no_exact = ({"mathema.sweep_inexact": {
        "points": len(inexact), "first": _where(inexact[0])},
        **precision.meta()} if inexact else {})
    if precision.held_back:
        # a point with no exact value whose float64 result misses a
        # relation with no tolerance, or is past a tolerance by no more
        # than float64's precision, or past it by more with no run in a
        # child process reproducing that: unknown, never holds
        return ProofResult(
            "undecided",
            sketch=precision.held_back_words(
                _Scope(cj, names).ran(total)) + outside,
            meta=with_executed({"mathema.derive_route": "brute_force",
                                **_tried(grid), **counted, **no_exact,
                                **precision.held_back_meta(),
                                **_witnessed(computation_failure)},
                               executed_missing(deps)))
    if unexamined is not None:
        return ProofResult(
            "undecided",
            sketch=(f"{_holds_at(total, judged, _Scope(cj, names))}{outside}; every point "
                    f"executed; proven needs the function to be shown "
                    f"pure: {unexamined}; a body whose every call the "
                    f"examination reads, or a purity entry for that call, "
                    f"would make the sweep a proof"),
            meta=with_executed({"mathema.derive_route": "brute_force",
                                "mathema.sweep_holds": True, **_tried(grid),
                                **counted, **no_exact,
                                **_witnessed(computation_failure)},
                               executed_missing(deps)))
    if inexact:
        # every point ran and the claim held at each in float64, within
        # float64's precision wherever there is no exact value; such a
        # point caps the proof at float64
        scope = _Scope(cj, names)
        return ProofResult(
            "proven",
            sketch=precision.capped_words(
                scope.ran(total), _where(inexact[0]),
                _call_words(fn, facts, {**inexact[0], **literal_args}), cj) + outside,
            quantifier=scope.quantifier(names, total),
            meta=with_executed({"mathema.derive_route":
                                    "brute_force:within_float64",
                                **_tried(grid), **counted, **no_exact,
                                **precision.meta(proven=True, cj=cj),
                                **_witnessed(computation_failure)},
                               executed_missing(deps)))
    return ProofResult(
        "proven",
        sketch=_holds_at(total, judged, _Scope(cj, names)) + outside,
        quantifier=_Scope(cj, names).quantifier(names, total),
        meta=with_executed({"mathema.derive_route": "brute_force", **_tried(grid),
                            **counted, **_witnessed(computation_failure)},
                           executed_missing(deps)))


_STATEFUL = object()

#: the relations a ground claim is evaluated for: a value relation the
#: point evaluator decides
_GROUND_RELATIONS = frozenset({"==", "~=", "!=", "<=", ">=", "<", ">"})


def _calls_f(cj) -> bool:
    """Whether either side of the claim calls f."""
    import ast
    for side in (cj.lhs, cj.rhs):
        try:
            tree = ast.parse(side or "0", mode="eval")
        except SyntaxError:
            return False
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == "f" for n in ast.walk(tree)):
            return True
    return False


def _call_text(fn, facts, args: tuple, kwargs: dict) -> str:
    """One call's arguments as a point, `x = nan, k = 2`, each named by
    the parameter it binds; the arguments as written, `f(nan, 2)`, when
    they do not bind by name."""
    from .gates import _fmt_point
    params = list(facts.params)
    if len(args) <= len(params) and all(k in params for k in kwargs):
        point = {**dict(zip(params, args)), **kwargs}
        return _fmt_point(point, [p for p in params if p in point])
    return _written_call(args, kwargs)


def _written_call(args: tuple, kwargs: dict) -> str:
    """A call as written, `f(1, k=2)`."""
    from .probing import _fmt_coordinate, _fmt_value

    def shown(v):
        return _fmt_coordinate(v) if isinstance(v, float) else _fmt_value(v)
    parts = [shown(a) for a in args] + [
        f"{k}={shown(v)}" for k, v in kwargs.items()]
    return f"f({', '.join(parts)})"


def _ground_witness(fn, facts, calls: list, named: bool = True) -> str:
    """Intent:
        The calls a ground claim's evaluation made, as its witness: the
        raising call when one raised, else the one call made (`xs =
        []`), else every distinct call as written (`f(1), f(2)`). With
        `named` False every call is written as a call, never as a point
        of f's parameters: the form for a claim that binds a variable of
        the same name its calls never read.
    """
    raised = [c for c in calls if c[0] == "raised"]
    shown = raised[-1:] if raised else calls
    distinct: list = []
    for _kind, _out, args, kwargs in shown:
        key = (repr(args), repr(sorted(kwargs.items())))
        if key not in [k for k, _a, _kw in distinct]:
            distinct.append((key, args, kwargs))
    if len(distinct) == 1 and named:
        _key, args, kwargs = distinct[0]
        return _call_text(fn, facts, args, kwargs)
    return ", ".join(_written_call(args, kwargs)
                     for _key, args, kwargs in distinct)


def _ground_failure(deps, point: dict) -> str:
    """Intent:
        What the evaluation at `point` just run by `deps["evaluate"]`
        saw fail: the raise of its last raising call, else why a side
        has no value (a None the return type does not declare), else
        the two sides it compared (`3 vs -3`, noting a nan), else what
        the point's
        finite check reports.
    """
    evaluate = deps["evaluate"]
    raised = [c for c in evaluate.calls() if c[0] == "raised"]
    sides = evaluate.sides()
    if raised:
        return f"raised {raised[-1][1]}"
    if evaluate.no_value():
        return evaluate.no_value()  # :draft
    if sides is not None:
        from .probing import holds_nan
        return f"{sides[0]!r} vs {sides[1]!r}" + (
            ", and a nan is no value" if any(holds_nan(v) for v in sides)
            else "")
    found = deps["probe_finite"](point)
    return found if isinstance(found, str) else "the claim fails"


def call_witness(fn, facts, deps, point: dict,
                 named: bool = True) -> "str | None":
    """Intent:
        The witness of a failing point that names no coordinate of the
        claim: the evaluation re-run at `point`, its calls with what
        failed (`x = -3: 3 vs -3`, or with `named` False the calls as
        written, `f(-3): 3 vs -3`). None when the evaluation makes no
        call or does not fail there.
    """
    if deps["evaluate"](point) is not False:
        return None
    calls = deps["evaluate"].calls()
    if not calls:
        return None
    witness = _ground_witness(fn, facts, calls, named=named)
    return f"{witness}: {_ground_failure(deps, point)}"


def ground_proof(cj, fn, facts, bound_funcs):
    """Intent:
        A `ProofResult` for a ground claim, one that names no variable
        and calls f only at literal arguments (`f(nan) == 0`, `f([]) ==
        0`): the claim evaluated once, at its own calls. `disproven`
        when it fails there, the calls as the witness (`x = nan: raised
        ValueError`, `xs = []: 0.0 vs 1`), or when it is false there in
        exact arithmetic while the float computation agrees
        (`mathema.exact_witness`), or when its float64 gap past the
        tolerance and float64's precision is reproduced by a run in a
        fresh child process; `proven` when it holds exactly and the
        function is shown pure, or holds in float64 as `brute_force_proof`
        reads a point with no exact value; `undecided` with
        `BEYOND_PRECISION` when that reading holds the call back, and
        with `mathema.sweep_holds` when it holds but purity is not shown.
        None when the claim is not ground or the evaluation cannot
        decide it. A result that is not `disproven` carries, under
        `mathema.ground_pass_gap`, the gap its comparison passed with
        and the allowance there, `(gap, allowance)`, when the gap is
        not zero (`gates` evaluate's `largest_pass`).

    Notes:
        The relation is decided by the corroboration gate's point
        evaluator (`gates._point_evaluator`) at the empty point, so the
        computation allowance, the raise rule and the no-value rule are
        the ones every executed witness is judged by. A parameter the
        claim never reads is no coordinate of that point: each call
        binds what the claim passes it, and nothing is drawn.
    """
    seen: dict = {}
    result = _ground_proof(cj, fn, facts, bound_funcs, seen)
    if result is not None and result.status != "disproven" \
            and seen.get("largest") is not None:
        gap, allowance, _at = seen["largest"]
        result.meta["mathema.ground_pass_gap"] = (gap, allowance)
    if result is not None and result.status != "disproven" \
            and seen.get("float_failure"):
        result.meta[FLOAT_FAILURE] = seen["float_failure"]
    return result


def _ground_proof(cj, fn, facts, bound_funcs, seen: dict):
    """`ground_proof`, recording in `seen["largest"]` the largest gap a
    pass of the comparison fell within."""
    if cj.relation not in _GROUND_RELATIONS or cj.links or cj.free_vars \
            or cj.domain or cj.assuming or not _calls_f(cj):
        return None
    from .gates import _point_evaluator
    deps = _point_evaluator(cj, fn, facts, {}, bound_funcs, sequences=True)
    if deps is None or deps["names"]:
        return None
    evaluate = deps["evaluate"]
    verdict = evaluate({})
    seen["largest"] = evaluate.largest_pass()
    calls = evaluate.calls()
    if verdict is None or not calls:
        return None
    witness = _ground_witness(fn, facts, calls)
    ran_one = f"every point of the claim's own call ({_points(1)}) was run"
    kappa = _Kappa(cj, fn, facts)
    reading = None
    reproduced: dict = {}
    failure = (_failure_reading(cj, evaluate, {}, kappa)
               if verdict is False else None)
    computation_failure: dict = {}
    if failure is not None:
        # the call failed in float64: the witness the probe route takes
        seen["float_failure"] = f"{witness}: {_ground_failure(deps, {})}"
        kind, found = failure[0], failure[1]
        if kind == "exact":
            # past the tolerance by no more than the float run's rounding
            # explains, and true read exactly: the exact reading decides
            verdict, reading = True, found
        elif kind == "tolerated":
            verdict = True
        else:
            gap, bound, tolerance = found
            ok, why = ((False, "") if kind != "computed" else
                       _reproduced(cj, fn, {}, (), {}, evaluate.sides(),
                                   ground=True))
            if ok is False:
                held = _Precision()
                held.hold_back(_HELD_AS[kind], gap, bound, witness,
                               tolerance, why)
                return ProofResult(
                    "undecided", sketch=held.held_back_words(ran_one),
                    meta=with_executed({"mathema.derive_route": "brute_force",
                                        "mathema.sweep_inexact": {
                                            "points": 1, "first": witness},
                                        **held.held_back_meta()},
                                       executed_missing(deps)))
            if failure[2][0] is True:
                # true read exactly, failed by the float64 run past its
                # rounding: the mathematics line decides the call, and
                # the computation line has its witness
                computation_failure = {
                    "at": witness,
                    "counterexample": f"{witness}: {_ground_failure(deps, {})}",
                    "gap": gap, "tolerance": tolerance, "precision": bound}
                if ok is None:
                    computation_failure["not_reproduced"] = why
                verdict, reading = True, failure[2]
            else:
                reproduced = _corroborated(ok, why)
    if verdict is False:
        detail = _ground_failure(deps, {})
        if evaluate.sides() is not None:
            _corrections.record_miss(evaluate.sides(), {})
        return ProofResult(
            "disproven",
            sketch=f"the claim fails at its own call, {witness}",
            counterexample=f"{witness}: {detail}",
            witness={},
            meta=with_executed({"mathema.derive_route": "brute_force",
                                "mathema.witness_executed": True,
                                **reproduced},
                               executed_missing(deps)))
    computed = evaluate.sides()
    said, sides = reading or _exactly_at(cj, evaluate, {})
    if said is False:
        found = _exact_witness_words(witness, sides, computed)
        return ProofResult(
            "disproven",
            sketch=(f"the claim is false at its own call, {witness}, in "
                    f"exact arithmetic ({found['exact']}); the float "
                    f"computation agrees there within its allowance"),
            counterexample=(f"{witness}: {found['computed']}, within the "
                            f"float tolerance but false here in exact "
                            f"arithmetic ({found['exact']})"),
            witness={},
            meta=with_executed({"mathema.derive_route": "brute_force",
                                "mathema.witness_executed": True,
                                "mathema.exact_witness": {
                                    **found, "computation":
                                        "holds within its allowance"}},
                               executed_missing(deps)))
    sketch = f"the claim holds at its own call, {witness}"
    inexact = said is None
    precision = _Precision()
    if inexact:
        precision.add(evaluate.last_precision(), witness)
        measured = _float64_at(cj, computed, {}, kappa,
                               _returned_at(evaluate, {}))
        precision.inexact(measured, witness)
        band = _pass_reading(cj, computed, measured)
        if band is not None:
            gap, bound, tolerance = band[1]
            why = None
            if band[0] == "computed":
                ok, why = _reproduced(cj, fn, {}, (), {}, computed,
                                      ground=True)
                if ok is not False:
                    return ProofResult(
                        "disproven",
                        sketch=(f"the claim fails at its own call, {witness}: "  # :draft
                                f"the float64 gap of {_gap_text(gap)} is past "
                                f"the tolerance {_epsilon_text(tolerance)} and "
                                f"float64's precision there, "
                                f"{_corroborated_words(ok, why)}"),
                        counterexample=f"{witness}: {_ground_failure(deps, {})}",
                        witness={},
                        meta=with_executed({"mathema.derive_route": "brute_force",
                                            "mathema.witness_executed": True,
                                            **_corroborated(ok, why)},
                                           executed_missing(deps)))
            precision.hold_back(NOT_REPRODUCED if band[0] == "computed"
                                else band[0], gap, bound, witness,
                                tolerance, why)
            return ProofResult(
                "undecided", sketch=precision.held_back_words(ran_one),
                meta=with_executed({"mathema.derive_route": "brute_force",
                                    "mathema.sweep_inexact": {
                                        "points": 1, "first": witness},
                                    **precision.held_back_meta()},
                                   executed_missing(deps)))
    if facts.is_pure is not True or _examination_obstacle(fn) is not None:
        return ProofResult(
            "undecided",
            sketch=(f"{sketch}; proven needs the function to be shown "
                    f"pure, and one call says nothing about the next"),
            meta=with_executed({"mathema.derive_route": "brute_force",
                                "mathema.sweep_holds": True,
                                **({"mathema.sweep_inexact": {
                                        "points": 1, "first": witness},
                                    **precision.meta()} if inexact else {}),
                                **_witnessed(computation_failure)},
                               executed_missing(deps)))
    if inexact:
        # the call ran and the claim held in float64, within float64's
        # precision; its value has no exact reading, so the proof is
        # capped at float64
        return ProofResult(
            "proven",
            sketch=precision.capped_words(
                f"every point of the claim's own call ({_points(1)}) was run",
                witness, witness, cj),
            meta=with_executed({"mathema.derive_route":
                                    "brute_force:within_float64",
                                "mathema.sweep_inexact": {
                                    "points": 1, "first": witness},
                                **precision.meta(proven=True, cj=cj),
                                **_witnessed(computation_failure)},
                               executed_missing(deps)))
    return ProofResult(
        "proven", sketch=sketch,
        meta=with_executed({"mathema.derive_route": "brute_force",
                            **_witnessed(computation_failure)},
                           executed_missing(deps)))


def _examination_obstacle(fn):
    """Intent:
        What stands between a clean sweep of `fn` and a proof: None when
        the strict examination finds nothing (`_examined_clean`), the
        text of the first site it cannot read when that is all it finds,
        and `_STATEFUL` when it finds a write, a hidden read or an
        order-sensitive reduction, where a call's result can depend on
        the calls before it and no point of the sweep stands alone.
    """
    from ._examine import examine
    effects = examine(fn)
    if (effects.writes or effects.hidden_reads or effects.order_sensitive
            or effects.unknown_writes):
        return _STATEFUL
    fixed = {text for _module, _name, text in effects.module_reads}
    for site in effects.unknowns:
        if site.text not in fixed:
            return str(site.text)
    return None


def _point_cost(trial: list, run) -> float:
    """Intent:
        The seconds one point of a sweep takes once the sweep is under
        way: `run` is called on the first point of `trial` untimed,
        since the first call of a run pays for what is read and built
        once (the exact reading of the body, an import), and then on
        every point of `trial`, timed, the mean of those calls.
    """
    import time
    if not trial:
        return 0.0
    run(trial[0])
    started = time.perf_counter()
    for pt in trial:
        run(pt)
    return (time.perf_counter() - started) / len(trial)


def _sweep_plan(cj, fn, facts, names, grid, deps):
    """Intent:
        None when the grid's admitted points number at most
        `SWEEP_POINT_BUDGET`: every point is run. Otherwise the partial
        plan (`_partial_plan`).
    """
    from . import _discontinuities as D
    admits = deps["admits"]
    points = [pt for pt in D.grid_points(names, grid) if admits(pt)]
    if not points or len(points) <= SWEEP_POINT_BUDGET:
        return None
    return _partial_plan(cj, fn, facts, points)


def _partial_plan(cj, fn, facts, points: list):
    """Intent:
        The partial plan over `points` (`gates._FinitePlan`): every point
        at a discontinuity (`_discontinuities`), then a seeded sample of
        `_PARTIAL_SAMPLE` points.
    """
    import random

    from . import _discontinuities as D
    from ._sampling import _RNG_SEED
    from .gates import _FinitePlan
    found = D.discontinuities(cj, fn, facts)
    hits = D.on_grid(found, points)
    rng = random.Random(_RNG_SEED)
    sample = rng.sample(points, min(_PARTIAL_SAMPLE, len(points)))
    return _FinitePlan(hits + sample, len(sample), D.Coverage(
        total=len(points), at_discontinuities=len(hits),
        discontinuity_words=D.words_of(found), random=len(sample)))


def _sweep_clock() -> float:
    """The seconds clock a sweep's failsafe reads (`time.perf_counter`)."""
    import time
    return time.perf_counter()


def _failsafe_seconds(share: float) -> float:
    """`share` of the extensive proof cap (`_timeout`), read when asked:
    a sweep that runs past it is cut short before that cap ends it."""
    from . import _timeout
    return share * _timeout.EXTENSIVE_TIMEOUT_SECONDS


def _examined_clean(fn) -> bool:
    """Whether the strict examination of `fn` finds nothing that could
    make two calls at one point differ or leave something behind.

    Notes:
        A read of a module-level value the call itself never writes is
        no obstacle: nothing but the sweep runs while it lasts, so that
        value is the same at every point it visits."""
    from ._examine import examine
    effects = examine(fn)
    fixed = {text for _module, _name, text in effects.module_reads}
    return not (effects.writes or effects.hidden_reads
                or effects.order_sensitive
                or effects.unknown_writes
                or any(site.text not in fixed for site in effects.unknowns))
