# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Regions of a function and their weights under the input measure mu.

A region is a path through the function that returns, with its guard:
the condition on the parameters under which an input takes that path.
The paths come from the engine: `lift_piecewise` for a body with `if`
statements, `lift_symbolic` for one without, and a single path with
guard True for a straight-line body. Written raise guards come from the
same lift and implicit ones (a division by zero, a logarithm of a
negative) from `partiality_walk`.

- A path the engine, or the exact cell count below, shows holds at no
  real point is dropped.
- A path that ends in a raise is refused input. It is reported apart,
  as a `Refused` with its share of the whole domain, and carries no
  region weight.
- The None case of an Optional parameter is not a region either: it is
  reported apart, as a `NoneCase` naming the parameter, and carries no
  weight.
- What the engine does not enumerate or decide (a loop, a condition it
  does not state, a call whose branches it does not follow, a raise walk
  that stopped early, paths past the bound) is one remainder region, with
  its causes.

The measure mu is a product over the numeric parameters, on their real
values (None excluded).

- A real parameter with a stated bounded interval takes length on it.
  Any other real parameter takes the counting measure on the finite
  float64 values, with -0.0 and 0.0 one value, restricted to a stated
  half-bounded interval where there is one.
- An integer parameter with a stated bounded interval takes the
  counting measure on the integers in it. With no bounded interval it
  takes the magnitude bands (`integer_measure="magnitude_bands"`): 127
  equally likely cells, zero and, for each sign, the band of k-bit
  magnitudes [2**k, 2**(k+1)) for k = 0 to 62, uniform within a band;
  -2**63 lies in no band and weighs nothing. Under
  `integer_measure="int64_count"` it takes the counting measure on the
  64-bit integers instead.
- Text and collection parameters carry no measure: no enumerated guard
  mentions them.

The weight of a returning region r is mu(r) / mu(accepted), where the
accepted inputs are the real values not refused, and the remainder takes
the rest, so the returning regions and the remainder sum to 1.

A share is exact when every relation in the guards involves one
parameter and its solution set has finitely many ends. The line of each
parameter is then cut at those ends into cells (the open intervals
between them and the ends themselves), every relation is constant on
each cell, and mu is summed over the products of cells where a guard
holds. Otherwise the shares of the guards that are not exact are
estimated together by seeded draws from mu: they split the mass the
exact guards leave in proportion to the draws that land in each, and the
standard error of each share is stored beside it.

Nothing here calls the function: the engine reads its source.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import math
import random
import struct
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any

import sympy
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational

from mathema.scores.clarity.types import REMAINDER, Region, Rules

# Finite float64 values

MAX_ORDINAL = 0x7FEFFFFFFFFFFFFF
"""The ordinal of the largest finite double, the bit pattern of
1.7976931348623157e308."""

FINITE_DOUBLES = 2 * MAX_ORDINAL + 1
"""The number of finite float64 values, with -0.0 and 0.0 counted as
one value: 2**64 - 2**53 - 1."""

INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1


def double_ordinal(x: float) -> int:
    """The position of a finite double in the ordered finite doubles,
    0 at zero (both signs), k for the k-th double above zero and -k for
    its negation."""
    if not math.isfinite(x):
        raise ValueError(f"{x!r} is not a finite double")
    if x == 0.0:
        return 0
    bits = struct.unpack("<q", struct.pack("<d", abs(x)))[0]
    return bits if x > 0 else -bits


def double_of_ordinal(k: int) -> float:
    """The finite double at ordinal `k`, the inverse of
    `double_ordinal`."""
    if abs(k) > MAX_ORDINAL:
        raise ValueError(f"ordinal {k} is past the finite doubles")
    v = struct.unpack("<d", struct.pack("<q", abs(k)))[0]
    return v if k >= 0 else -v


class _NotExact(Exception):
    """A share that the cell count cannot state exactly."""


def _exact(v: Any) -> sympy.Expr:
    """`v` as an exact sympy number; a float becomes the rational it
    stores. NaN is refused with ValueError."""
    if isinstance(v, bool):
        return sympy.Integer(int(v))
    if isinstance(v, int):
        return sympy.Integer(v)
    if isinstance(v, float):
        if math.isnan(v):
            raise ValueError("nan is not a number on the line")
        if math.isinf(v):
            return sympy.oo if v > 0 else -sympy.oo
        return sympy.Rational(v)
    out = sympy.sympify(v)
    if out is sympy.nan:
        raise ValueError("nan is not a number on the line")
    return out


def _truth(rel: Any) -> bool:
    """A comparison of numbers as a Python bool."""
    if rel is sympy.true or rel is True:
        return True
    if rel is sympy.false or rel is False:
        return False
    raise _NotExact(f"{rel} is not decided")


def _ceil_ordinal(b: Any, strict: bool) -> int:
    """The ordinal of the smallest finite double above `b` (`strict`)
    or at or above it; MAX_ORDINAL + 1 when there is none."""
    if b == -sympy.oo:
        return -MAX_ORDINAL
    if b == sympy.oo:
        return MAX_ORDINAL + 1
    f = float(b)
    if f == math.inf:
        return MAX_ORDINAL + 1
    if f == -math.inf:
        return -MAX_ORDINAL

    def ok(k: int) -> bool:
        d = sympy.Rational(double_of_ordinal(k))
        return _truth(d > b if strict else d >= b)

    k = double_ordinal(f)
    while k > -MAX_ORDINAL and ok(k - 1):
        k -= 1
    while k <= MAX_ORDINAL and not ok(k):
        k += 1
    return k


def _floor_ordinal(b: Any, strict: bool) -> int:
    """The ordinal of the largest finite double below `b` (`strict`)
    or at or below it; -MAX_ORDINAL - 1 when there is none."""
    return -_ceil_ordinal(-b, strict)


def doubles_between(lo: Any, hi: Any, lo_open: bool = False,
                    hi_open: bool = False) -> int:
    """The number of finite doubles x with lo <= x <= hi, either end
    strict when open; -0.0 and 0.0 count once. The ends may be any real
    numbers, rational or not, or infinite."""
    lo, hi = _exact(lo), _exact(hi)
    return max(0, _floor_ordinal(hi, hi_open)
               - _ceil_ordinal(lo, lo_open) + 1)


def integers_between(lo: Any, hi: Any, lo_open: bool = False,
                     hi_open: bool = False) -> int:
    """The number of 64-bit integers k with lo <= k <= hi, either end
    strict when open."""
    first, last = _integer_range(lo, hi, lo_open, hi_open)
    return max(0, last - first + 1)


def _integer_range(lo: Any, hi: Any, lo_open: bool,
                   hi_open: bool) -> tuple[int, int]:
    """The first and last 64-bit integers between lo and hi."""
    lo, hi = _exact(lo), _exact(hi)
    if lo == -sympy.oo:
        first = INT64_MIN
    else:
        first = int(sympy.floor(lo)) + 1 if lo_open else int(sympy.ceiling(lo))
    if hi == sympy.oo:
        last = INT64_MAX
    else:
        last = int(sympy.ceiling(hi)) - 1 if hi_open else int(sympy.floor(hi))
    return max(first, INT64_MIN), min(last, INT64_MAX)


MAGNITUDE_BANDS = 127
"""The cells of the magnitude-band measure: zero, and 63 bands of each
sign."""


def _bands() -> list[tuple[int, int]]:
    """The magnitude-band cells as (first, last) integer pairs: zero,
    then for k = 0 to 62 the positive band [2**k, 2**(k+1) - 1] and its
    negation."""
    cells = [(0, 0)]
    for k in range(63):
        cells.append((2 ** k, 2 ** (k + 1) - 1))
        cells.append((-(2 ** (k + 1) - 1), -(2 ** k)))
    return cells


_BAND_CELLS = _bands()


def _band_overlaps(lo: Any, hi: Any, lo_open: bool,
                   hi_open: bool) -> list[tuple[int, int, int]]:
    """For each band the integers between lo and hi fall in: the first
    and last such integer and the band's size."""
    first, last = _integer_range(lo, hi, lo_open, hi_open)
    out = []
    for a, b in _BAND_CELLS:
        f, g = max(first, a), min(last, b)
        if f <= g:
            out.append((f, g, b - a + 1))
    return out


def magnitude_band_share(lo: Any, hi: Any, lo_open: bool = False,
                         hi_open: bool = False) -> sympy.Rational:
    """The share of the magnitude-band measure on the integers between lo
    and hi: each of the 127 cells weighs 1/127, spread evenly over its
    integers."""
    total = sum((sympy.Rational(g - f + 1, size)
                 for f, g, size in _band_overlaps(lo, hi, lo_open,
                                                  hi_open)),
                sympy.Integer(0))
    return total / MAGNITUDE_BANDS


# Records


@dataclass(frozen=True)
class RegionRules(Rules):
    """The parameters of the measure, with those the regions read.

    `max_paths` is the number of returning paths kept before the rest
    go to the remainder, `estimate_draws` the number of draws for a
    share that is not exact, `seed` the seed of those draws, and
    `max_cells` the largest product of cells counted exactly before the
    shares are estimated instead.
    """

    integer_measure: str = "magnitude_bands"
    max_paths: int = 64
    estimate_draws: int = 4000
    seed: int = 20261207
    max_cells: int = 20000

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.integer_measure not in INTEGER_MEASURES:
            raise ValueError(f"unknown integer measure "
                             f"{self.integer_measure!r}")
        if self.max_paths < 1 or self.estimate_draws < 1:
            raise ValueError("max_paths and estimate_draws are positive")


INTEGER_MEASURES = ("magnitude_bands", "int64_count")
"""The measures on an integer parameter with no bounded interval:
magnitude_bands, even across the 127 magnitude cells; int64_count,
the counting measure on the 64-bit integers."""


def region_rules(rules: Rules) -> RegionRules:
    """`rules` with the region parameters at their defaults where it
    does not carry them. The integer measure "float64_count", the
    default of a plain `Rules`, reads as "magnitude_bands"."""
    if isinstance(rules, RegionRules):
        return rules
    values = {f.name: getattr(rules, f.name) for f in fields(Rules)}
    if values["integer_measure"] == "float64_count":
        values["integer_measure"] = "magnitude_bands"
    return RegionRules(**values)


@dataclass(frozen=True)
class PathRegion(Region):
    """A region with its guard.

    `guard` is a sympy condition over the numeric parameters, one real
    symbol per parameter name, true exactly on the inputs of the region.
    `value` is the returned expression where the engine lifted it.
    """

    guard: Any = sympy.true
    value: Any = None


@dataclass(frozen=True)
class NoneCase:
    """The inputs with None in the Optional parameter `parameter`. They
    are not a region and carry no weight."""

    parameter: str


@dataclass(frozen=True)
class Refused:
    """Inputs on which a path ends in a raise.

    `share` is mu of these inputs over the whole domain, `share_error`
    its standard error where estimated, `exception` the class name
    raised where the engine reads one, and `written` whether the raise
    is a statement in the body rather than implicit in an operation.
    """

    guard: Any
    exception: str | None
    share: float
    share_error: float = 0.0
    written: bool = True


@dataclass(frozen=True)
class Axis:
    """The measure on one numeric parameter.

    `form` is "length" (uniform on a bounded interval), "doubles"
    (counting measure on the finite doubles), "integers" (counting
    measure on the 64-bit integers) or "bands" (the magnitude bands),
    each within [lo, hi]. `optional` says whether the parameter also
    takes None, which lies outside this measure.
    """

    name: str
    form: str
    lo: Any = -sympy.oo
    hi: Any = sympy.oo
    lo_open: bool = False
    hi_open: bool = False
    integer: bool = False
    optional: bool = False

    def _clip(self, a: Any, b: Any, a_open: bool,
              b_open: bool) -> tuple[Any, bool, Any, bool]:
        """The interval from a to b intersected with [lo, hi]."""
        if _truth(a > self.lo):
            lo, lo_open = a, a_open
        elif _truth(a < self.lo):
            lo, lo_open = self.lo, self.lo_open
        else:
            lo, lo_open = a, a_open or self.lo_open
        if _truth(b < self.hi):
            hi, hi_open = b, b_open
        elif _truth(b > self.hi):
            hi, hi_open = self.hi, self.hi_open
        else:
            hi, hi_open = b, b_open or self.hi_open
        return lo, lo_open, hi, hi_open

    def mass(self, a: Any, b: Any, a_open: bool, b_open: bool) -> Any:
        """mu of the interval from a to b inside [lo, hi], unnormalised."""
        lo, lo_open, hi, hi_open = self._clip(a, b, a_open, b_open)
        if self.form == "length":
            return sympy.Max(hi - lo, 0)
        if self.form == "integers":
            return sympy.Integer(integers_between(lo, hi, lo_open, hi_open))
        if self.form == "bands":
            return magnitude_band_share(lo, hi, lo_open, hi_open)
        return sympy.Integer(doubles_between(lo, hi, lo_open, hi_open))

    def point_mass(self, p: Any) -> Any:
        """mu of the single value p, unnormalised."""
        return self.mass(p, p, False, False) if self.form != "length" \
            else sympy.Integer(0)

    def total(self) -> Any:
        """mu of the whole parameter range, unnormalised."""
        return self.mass(self.lo, self.hi, self.lo_open, self.hi_open)

    def sample_in(self, rng: random.Random, a: Any, b: Any, a_open: bool,
                  b_open: bool) -> float | int:
        """One draw from this measure restricted to the interval from a
        to b, which must hold some of its mass."""
        lo, lo_open, hi, hi_open = self._clip(a, b, a_open, b_open)
        if self.form == "length":
            lo_f, hi_f = float(lo), float(hi)
            return lo_f + (hi_f - lo_f) * rng.random()
        if self.form == "integers":
            first, last = _integer_range(lo, hi, lo_open, hi_open)
            return rng.randint(first, last)
        if self.form == "bands":
            cells = _band_overlaps(lo, hi, lo_open, hi_open)
            weights = [Fraction(g - f + 1, size) for f, g, size in cells]
            pick = Fraction(rng.getrandbits(64), 2 ** 64) * sum(weights)
            for (f, g, _), w in zip(cells, weights):
                if pick < w:
                    return rng.randint(f, g)
                pick -= w
            f, g, _ = cells[-1]
            return rng.randint(f, g)
        first = _ceil_ordinal(lo, lo_open)
        last = _floor_ordinal(hi, hi_open)
        return double_of_ordinal(rng.randint(first, last))

    def sample(self, rng: random.Random) -> float | int:
        """One draw from this measure."""
        return self.sample_in(rng, self.lo, self.hi, self.lo_open,
                              self.hi_open)


@dataclass(frozen=True)
class Partition:
    """A function's input domain as the engine divides it.

    `regions` are the returning regions and the remainder, weights
    summing to 1; `refused` the inputs on which a path raises;
    `none_cases` the None case of each Optional parameter; `axes` the
    measure on each numeric parameter and `unmeasured` the parameters
    with none (text, collections); `dropped` the number of paths shown
    impossible.
    """

    regions: tuple[Region, ...]
    refused: tuple[Refused, ...]
    axes: tuple[Axis, ...]
    unmeasured: tuple[str, ...] = ()
    dropped: int = 0
    none_cases: tuple[NoneCase, ...] = ()


# The measure on each parameter

_NUMERIC_KINDS = ("scalar", "unknown", "int", "float")


def _is_optional(annotation: Any) -> bool:
    return type(None) in typing.get_args(annotation)


def _is_int(annotation: Any) -> bool:
    if annotation is int:
        return True
    return int in typing.get_args(annotation) and \
        float not in typing.get_args(annotation)


def _interval(spec: Any) -> tuple[Any, Any, bool, bool]:
    """A stated interval as (lo, hi, lo_open, hi_open)."""
    if isinstance(spec, sympy.Interval):
        return spec.start, spec.end, bool(spec.left_open), \
            bool(spec.right_open)
    lo, hi = spec
    lo = -sympy.oo if lo is None else _exact(lo)
    hi = sympy.oo if hi is None else _exact(hi)
    if not _truth(lo <= hi):
        raise ValueError(f"interval {spec!r} is empty")
    return lo, hi, False, False


def _axes(fn: Callable[..., Any], facts: Any,
          domain: Mapping[str, Any] | None,
          rules: RegionRules) -> tuple[tuple[Axis, ...], tuple[str, ...]]:
    """The measure on each numeric parameter, and the names of the
    parameters with none."""
    names = list(facts.params or ())
    try:
        hints = typing.get_type_hints(fn)
    except Exception:
        hints = dict(getattr(fn, "__annotations__", {}) or {})
    try:
        defaults = {k: p.default for k, p in
                    inspect.signature(fn).parameters.items()}
    except (TypeError, ValueError):
        defaults = {}
    kinds = dict(getattr(facts, "param_kinds", None) or {})
    domain = dict(domain or {})
    unknown = set(domain) - set(names)
    if unknown:
        raise ValueError(f"domain names {sorted(unknown)}, which are "
                         f"not parameters")
    axes, others = [], []
    for name in names:
        ann = hints.get(name)
        if ann is bool or kinds.get(name) not in _NUMERIC_KINDS:
            if name in domain:
                raise ValueError(f"parameter {name!r} has no numeric "
                                 f"measure to bound")
            others.append(name)
            continue
        optional = _is_optional(ann) or defaults.get(name, 0) is None
        integer = kinds.get(name) == "int" or _is_int(ann)
        if name in domain:
            lo, hi, lo_open, hi_open = _interval(domain[name])
        else:
            lo, hi, lo_open, hi_open = -sympy.oo, sympy.oo, False, False
        bounded = lo.is_finite and hi.is_finite
        if integer:
            if bounded or rules.integer_measure == "int64_count":
                form = "integers"
            else:
                form = "bands"
        elif bounded:
            form = "length"
            if not _truth(lo < hi):
                raise ValueError(f"interval for {name!r} has no length")
        else:
            form = "doubles"
        axis = Axis(name, form, lo, hi, lo_open, hi_open, integer, optional)
        if axis.total() == 0:
            raise ValueError(f"the interval for {name!r} holds no value "
                             f"of its measure")
        axes.append(axis)
    return tuple(axes), tuple(others)


# Paths from the engine


@dataclass
class _Paths:
    """What the engine enumerates: returning arms in order, each a
    (value, condition) pair whose condition holds only where no earlier
    arm's does; raise guards as (condition, exception, written); and
    the causes, when the body is not enumerated at all."""

    arms: list
    raises: list
    causes: list
    unread: str | None = None


_STRAIGHT_BLOCKERS = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While,
                      ast.Try, ast.With, ast.AsyncWith, ast.BoolOp,
                      ast.Raise, ast.Assert, ast.comprehension, ast.Lambda,
                      ast.Yield, ast.YieldFrom, ast.Await, ast.Match)

_TOTAL_CALLS = frozenset({"abs", "min", "max", "float", "int", "round",
                          "pow"})


def _straight(fdef: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether the body is one path: no branch, loop, handler or raise,
    and one return with a value, at the end."""
    body = [s for s in fdef.body
            if not (isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant))]
    if not body or not isinstance(body[-1], ast.Return) \
            or body[-1].value is None:
        return False
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, _STRAIGHT_BLOCKERS):
            return False
        if isinstance(node, ast.Return) and node is not body[-1]:
            return False
    return True


def _call_name(node: ast.Call) -> str:
    try:
        return ast.unparse(node.func)
    except Exception:
        return "a call"


def _diagnose(fdef: ast.FunctionDef | ast.AsyncFunctionDef,
              facts: Any) -> list[str]:
    """Why the engine does not enumerate this body, as found in its
    syntax: one cause per construct, with its line in the function."""
    causes: list[str] = []
    if getattr(facts, "recursion", False):
        causes.append("recursion")
    kinds = dict(getattr(facts, "param_kinds", None) or {})
    for name, kind in kinds.items():
        if kind not in _NUMERIC_KINDS and kind != "string":
            causes.append(f"a {kind} parameter {name}")
    for node in ast.walk(fdef):
        line = getattr(node, "lineno", 0)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            causes.append(f"a loop at line {line}")
        elif isinstance(node, ast.comprehension):
            causes.append(f"a comprehension at line "
                          f"{getattr(node.iter, 'lineno', 0)}")
        elif isinstance(node, (ast.Try, ast.With, ast.AsyncWith,
                               ast.Match)):
            causes.append(f"a {type(node).__name__} statement at line "
                          f"{line}")
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            test = node.test
            calls = [n for n in ast.walk(test) if isinstance(n, ast.Call)]
            if calls:
                causes.append(f"a call to {_call_name(calls[0])} in a "
                              f"condition at line {line}")
            elif any(isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn))
                     for n in ast.walk(test) if isinstance(n, ast.Compare)
                     for op in n.ops):
                causes.append(f"an identity or membership test at line "
                              f"{line}")
            elif not isinstance(test, (ast.Compare, ast.BoolOp,
                                       ast.UnaryOp)):
                causes.append(f"a truth test of a value at line {line}")
        if isinstance(node, ast.Return):
            if node.value is None or (isinstance(node.value, ast.Constant)
                                      and node.value.value is None):
                causes.append(f"a return with no value at line {line}")
            else:
                for n in ast.walk(node.value):
                    if isinstance(n, ast.Call):
                        name = _call_name(n)
                        if name in _TOTAL_CALLS or name.startswith("math."):
                            continue
                        causes.append(f"a call to {name} at line {line}, "
                                      f"whose branches are not followed")
    if not any(isinstance(n, ast.Return) for n in ast.walk(fdef)) \
            and any(isinstance(n, ast.Raise) for n in ast.walk(fdef)):
        causes.append("no path returns")
    return causes or ["the engine does not lift this body"]


def _arms(expr: Any) -> list[tuple[Any, Any]]:
    if isinstance(expr, sympy.Piecewise):
        return [(e, c) for e, c in expr.args]
    return [(expr, sympy.true)]


def _function_def(facts: Any) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    tree = getattr(facts, "tree", None)
    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return tree
    if tree is None:
        return None
    return next((n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None)


def _paths(fn: Callable[..., Any], facts: Any) -> _Paths:
    """The paths of `fn` as the engine enumerates them."""
    from mathema import lift_symbolic
    from mathema.symbolic._conditioned import lift_piecewise
    from mathema.symbolic._partiality import partiality_walk

    fdef = _function_def(facts)
    if fdef is None:
        return _Paths([], [], ["no source"])
    written: list = []
    if facts.branch_count:
        try:
            lifted = lift_piecewise(fn, facts)
        except Exception as exc:
            return _Paths([], [], [f"lift_piecewise failed: "
                                   f"{type(exc).__name__}"])
        if lifted is None:
            return _Paths([], [], _diagnose(fdef, facts))
        arms = _arms(lifted.expr)
        written = [(c, e, True) for c, e in lifted.raise_guards]
    elif _straight(fdef):
        arms = [(None, sympy.true)]
    else:
        try:
            lifted = lift_symbolic(fn, facts)
        except Exception:
            lifted = None
        if lifted is None:
            return _Paths([], [], _diagnose(fdef, facts))
        arms = _arms(lifted.expr)
    unread = None
    implicit: list = []
    try:
        missed: list = []
        opaque: list = []
        guards, stopped = partiality_walk(fn, facts, missed_out=missed,
                                          opaque_out=opaque)
        if stopped is not None:
            unread = f"the raise walk stopped at {stopped}"
        elif missed:
            unread = f"the raise walk did not state {missed[0]}"
        elif opaque:
            unread = f"the raise walk did not read {opaque[0]}"
        implicit = [(c, e, False) for c, e in guards if c is not sympy.false]
    except Exception as exc:
        unread = f"the raise walk failed: {type(exc).__name__}"
    return _Paths(arms, written + implicit, [], unread)


# Guards


def _nearest_double(r: sympy.Rational) -> sympy.Rational:
    return sympy.Rational(float(Fraction(int(r.p), int(r.q))))


def _python_constants(guard: Any) -> Any:
    """`guard` with each constant compared directly with a parameter
    replaced by the double Python compares against: the lift reads the
    literal 0.1 as 1/10, while `x < 0.1` compares x with the double
    nearest 1/10."""
    def snap(rel: Relational) -> Relational:
        lhs, rhs = rel.lhs, rel.rhs
        if lhs.is_Symbol and rhs.is_Rational and not rhs.is_Integer:
            return rel.func(lhs, _nearest_double(rhs))
        if rhs.is_Symbol and lhs.is_Rational and not lhs.is_Integer:
            return rel.func(_nearest_double(lhs), rhs)
        return rel
    if guard in (sympy.true, sympy.false):
        return guard
    return guard.replace(lambda e: isinstance(e, Relational), snap)


def _onto(guard: Any, symbols: Mapping[str, sympy.Symbol]) -> Any:
    """`guard` over the measure's symbols, matched by name."""
    if guard in (sympy.true, sympy.false):
        return guard
    free: set = getattr(guard, "free_symbols", set())
    missing = sorted(str(s) for s in free if str(s) not in symbols)
    if missing:
        raise _NotExact(f"a condition over {', '.join(missing)}, which "
                        f"has no numeric measure")
    return _python_constants(guard.xreplace(
        {s: symbols[str(s)] for s in free}))


def _compile(expr: Any, index: Mapping[Any, int]
             ) -> Callable[[Sequence[bool | None]], bool | None]:
    """`expr`, a boolean combination of the atoms in `index`, as a
    function of the atoms' truth values in three-valued logic: an atom
    whose truth is not known is None, and the result is None when the
    known atoms do not decide `expr`."""
    if expr is sympy.true:
        return lambda t: True
    if expr is sympy.false:
        return lambda t: False
    if expr in index:
        i = index[expr]
        return lambda t: t[i]
    if isinstance(expr, sympy.Not):
        f = _compile(expr.args[0], index)

        def negation(t: Sequence[bool | None]) -> bool | None:
            v = f(t)
            return None if v is None else not v
        return negation
    if isinstance(expr, (sympy.And, sympy.Or)):
        fs = [_compile(a, index) for a in expr.args]
        decisive = isinstance(expr, sympy.Or)

        def junction(t: Sequence[bool | None]) -> bool | None:
            unknown = False
            for f in fs:
                v = f(t)
                if v is decisive:
                    return decisive
                if v is None:
                    unknown = True
            return None if unknown else not decisive
        return junction
    if isinstance(expr, sympy.logic.boolalg.BooleanFunction):
        return _compile(expr.to_nnf(), index)
    raise _NotExact(f"{expr} is not a combination of relations")


def _atoms(guard: Any) -> set:
    if guard in (sympy.true, sympy.false):
        return set()
    return set(guard.atoms(Relational))


def _ends(atom: Relational) -> list | None:
    """The finite ends of the solution set of a relation in one real
    symbol, or None when sympy cannot state that set by finitely many
    intervals and points."""
    from mathema._timeout import (FAST_TIMEOUT_SECONDS, _WallClockExpired,
                                  _with_timeout)
    try:
        solved = _with_timeout(atom.as_set, FAST_TIMEOUT_SECONDS)
    except (Exception, _WallClockExpired):
        return None
    out: list = []

    def walk(s: Any) -> bool:
        if isinstance(s, sympy.Union):
            return all(walk(a) for a in s.args)
        if isinstance(s, sympy.Interval):
            out.extend(e for e in (s.start, s.end) if e.is_finite)
            return True
        if isinstance(s, sympy.FiniteSet):
            if not all(e.is_real and e.is_finite for e in s.args):
                return False
            out.extend(s.args)
            return True
        return s in (sympy.S.EmptySet, sympy.S.Reals)

    return out if walk(solved) else None


def _cells(ends: list) -> list[tuple[Any, Any, bool, Any]]:
    """The line cut at `ends`: the open intervals between consecutive
    ends and the ends themselves, each as (a, b, open, representative),
    a point being a == b with open False."""
    points: list = []
    for e in sorted(ends, key=lambda v: sympy.N(v, 60)):
        if not points or (e - points[-1]).is_zero is not True:
            points.append(e)
    if not points:
        return [(-sympy.oo, sympy.oo, True, sympy.Integer(0))]
    cells = [(-sympy.oo, points[0], True, points[0] - 1)]
    for a, b in zip(points, points[1:]):
        cells.append((a, a, False, a))
        cells.append((a, b, True, (a + b) / 2))
    cells.append((points[-1], points[-1], False, points[-1]))
    cells.append((points[-1], sympy.oo, True, points[-1] + 1))
    return cells


# Shares of the pieces


@dataclass
class _Shares:
    """mu of each piece over the numeric part of the domain, an exact
    sympy number where no draw entered it, else a float; the standard
    error of each; and whether each piece may hold at some real point."""

    mass: list
    error: list
    possible: list


@dataclass(frozen=True)
class _Cell:
    """One cell of one parameter's line: its interval, its probability
    under the parameter's measure, and the truth of the relations on
    that parameter there."""

    axis: int
    a: Any
    b: Any
    open: bool
    p: Any
    truths: tuple[tuple[int, bool], ...]


def _lines(atoms: Sequence[Relational], axes: Sequence[Axis],
           symbols: Mapping[str, sympy.Symbol],
           rules: RegionRules) -> list[list[_Cell]]:
    """The cells of each parameter that some relation in one parameter
    with a stated solution set cuts; relations of any other shape stay
    unknown on every cell."""
    by_axis: dict[str, list[tuple[int, Relational, list]]] = {}
    for k, atom in enumerate(atoms):
        if len(atom.free_symbols) != 1:
            continue
        ends = _ends(atom)
        if ends is None:
            continue
        (sym,) = atom.free_symbols
        by_axis.setdefault(str(sym), []).append((k, atom, ends))
    lines: list[list[_Cell]] = []
    width = 1
    for j, axis in enumerate(axes):
        mine = by_axis.get(axis.name)
        if not mine:
            continue
        rows = _axis_cells(j, axis, symbols[axis.name], mine)
        if not rows:
            continue
        width *= len(rows)
        if width > rules.max_cells:
            return []
        lines.append(rows)
    return lines


def _axis_cells(j: int, axis: Axis, sym: sympy.Symbol,
                mine: list[tuple[int, Relational, list]]) -> list[_Cell]:
    """The cells of one parameter cut at the ends of the relations in
    `mine`; a relation not decided at some cell is left unknown and its
    ends are not used."""
    total = axis.total()
    while mine:
        rows = []
        for a, b, is_open, rep in _cells([e for _, _, es in mine
                                          for e in es]):
            truths = []
            for k, atom, _ in mine:
                try:
                    truths.append((k, _truth(atom.subs(sym, rep))))
                except _NotExact:
                    mine = [m for m in mine if m[0] != k]
                    break
            else:
                rows.append(_Cell(j, a, b, is_open,
                                  axis.mass(a, b, is_open, is_open) / total,
                                  tuple(truths)))
                continue
            break
        else:
            return rows
    return []


def _shares(guards: Sequence[Any], axes: Sequence[Axis],
            symbols: Mapping[str, sympy.Symbol],
            rules: RegionRules) -> _Shares:
    """mu of each piece over the numeric part of the domain. The pieces
    are disjoint and cover it.

    Every product of cells on which the known relations decide which
    piece holds adds its probability to that piece exactly. On a product
    they leave undecided, draws from mu restricted to it split its
    probability among the pieces they land in."""
    n = len(guards)
    atoms = sorted(set().union(*(_atoms(g) for g in guards)),
                   key=sympy.default_sort_key)
    index = {a: i for i, a in enumerate(atoms)}
    compiled = [_compile(g, index) for g in guards]
    lines = _lines(atoms, axes, symbols, rules)
    exact: list[Any] = [sympy.Integer(0)] * n
    possible = [False] * n
    undecided = []
    for combo in itertools.product(*lines):
        truth: list[bool | None] = [None] * len(atoms)
        p: Any = sympy.Integer(1)
        for cell in combo:
            p *= cell.p
            for k, v in cell.truths:
                truth[k] = v
        values = [f(truth) for f in compiled]
        for i, v in enumerate(values):
            if v is not False:
                possible[i] = True
        if p == 0:
            continue
        sure = [i for i, v in enumerate(values) if v is True]
        if sure:
            exact[sure[0]] += p
        else:
            undecided.append((combo, p, truth))
    estimated = [0.0] * n
    variance = [0.0] * n
    entered = [False] * n
    if undecided:
        _estimate(undecided, guards, atoms, compiled, axes, symbols, rules,
                  estimated, variance, entered)
    mass = [float(exact[i]) + estimated[i] if entered[i] else exact[i]
            for i in range(n)]
    return _Shares(mass, [math.sqrt(v) for v in variance], possible)


def _estimate(undecided: Sequence[tuple[Any, Any, list]],
              guards: Sequence[Any], atoms: Sequence[Relational],
              compiled: Sequence[Callable[..., Any]],
              axes: Sequence[Axis], symbols: Mapping[str, sympy.Symbol],
              rules: RegionRules, estimated: list, variance: list,
              entered: list) -> None:
    """Split the probability of each undecided product of cells among
    the pieces by seeded draws restricted to it, adding each piece's
    share to `estimated` and the variance of that share to `variance`.
    A product no draw lands in is split equally among the pieces it
    leaves open, with an error of half its probability."""
    import mpmath
    syms = [symbols[a.name] for a in axes]
    unknown = {k for k in range(len(atoms))}
    evaluators = {k: sympy.lambdify(syms, atoms[k], modules="mpmath")
                  for k in unknown}
    rng = random.Random(rules.seed)
    whole = float(sum((p for _, p, _ in undecided), sympy.Integer(0)))
    for combo, p, truth in undecided:
        p_f = float(p)
        cells = {c.axis: c for c in combo}
        candidates = [i for i, f in enumerate(compiled) if f(truth) is None]
        single = len(cells) == len(axes) and all(not c.open
                                                 for c in cells.values())
        draws = 1 if single else max(32, round(rules.estimate_draws
                                               * p_f / whole))
        counts = [0] * len(guards)
        landed = 0
        for _ in range(draws):
            point = [a.sample_in(rng, cells[j].a, cells[j].b, cells[j].open,
                                 cells[j].open) if j in cells
                     else a.sample(rng) for j, a in enumerate(axes)]
            full = list(truth)
            for k, v in enumerate(full):
                if v is None:
                    full[k] = _atom_holds(atoms[k], syms, evaluators[k],
                                          point, mpmath)
            for i in candidates:
                if compiled[i](full) is True:
                    counts[i] += 1
                    landed += 1
                    break
        for i in candidates:
            entered[i] = True
            if landed == 0:
                estimated[i] += p_f / len(candidates)
                variance[i] += (p_f / 2) ** 2
                continue
            share = counts[i] / landed
            estimated[i] += p_f * share
            variance[i] += p_f ** 2 * share * (1 - share) / landed


def _atom_holds(atom: Relational, syms: Sequence[sympy.Symbol],
                fn: Callable[..., Any], point: Sequence[Any],
                mpmath: Any) -> bool:
    """Whether `atom` holds at `point`, in 53-bit arithmetic with an
    unbounded exponent, or exactly where that fails."""
    try:
        return bool(fn(*[mpmath.mpf(v) for v in point]))
    except Exception:
        return _truth(atom.xreplace(
            {s: _exact(v) for s, v in zip(syms, point)}))


# The partition


def _number(v: Any) -> float:
    return float(v)


def _clamp(w: float) -> float:
    return min(1.0, max(0.0, w))


def _none_cases(axes: Sequence[Axis]) -> tuple[NoneCase, ...]:
    return tuple(NoneCase(a.name) for a in axes if a.optional)


def _whole_remainder(cause: str, axes: tuple[Axis, ...],
                     others: tuple[str, ...]) -> Partition:
    return Partition((PathRegion(REMAINDER, 1.0, 0.0, cause, sympy.true,
                                 None),), (), axes, others, 0,
                     _none_cases(axes))


def _analyze(fn: Callable[..., Any]) -> Any:
    import mathema
    return mathema.analyze(fn)


def partition(fn: Callable[..., Any],
              domain: Mapping[str, Any] | None = None,
              rules: Rules = Rules()) -> Partition:
    """The returning regions of `fn`, the remainder and the refused
    input, weighed under mu.

    `domain` maps a parameter name to a stated interval, a pair
    (lo, hi) with None for an open end, or a sympy Interval.
    """
    rr = region_rules(rules)
    facts = _analyze(fn)
    axes, others = _axes(fn, facts, domain, rr)
    paths = _paths(fn, facts)
    if paths.causes:
        return _whole_remainder("not enumerated: " + "; ".join(paths.causes),
                                axes, others)
    symbols = {a.name: sympy.Symbol(a.name, real=True) for a in axes}
    try:
        arms = [(v, _onto(c, symbols)) for v, c in paths.arms]
        raises = [(_onto(c, symbols), e, w) for c, e, w in paths.raises]
    except _NotExact as exc:
        return _whole_remainder(f"not enumerated: {exc}", axes, others)
    from mathema._guard_region import region_is_empty

    def empty(g: Any) -> bool:
        return g is sympy.false or region_is_empty(g)

    dropped = 0
    refused_any = sympy.Or(*[g for g, _, _ in raises])
    pieces: list[tuple[str, Any, Any]] = []
    prior: Any = sympy.false
    for k, (value, cond) in enumerate(arms, start=1):
        guard = sympy.And(cond, sympy.Not(prior), sympy.Not(refused_any))
        prior = sympy.Or(prior, cond)
        if empty(guard):
            dropped += 1
            continue
        pieces.append((f"path{k}", guard, value))
    raise_pieces: list[tuple[Any, str | None, bool]] = []
    before: Any = sympy.false
    for g, e, w in raises:
        guard = sympy.And(g, sympy.Not(before))
        before = sympy.Or(before, g)
        if not empty(guard):
            raise_pieces.append((guard, e, w))

    causes: list[str] = []
    kept: list[tuple[str, Any, Any]] = []
    cut: list[tuple[str, Any, Any]] = []
    for rid, guard, value in pieces:
        if paths.unread is not None:
            cut.append((rid, guard, value))
            note = paths.unread
        elif value is not None and getattr(value, "has", None) \
                and value.has(AppliedUndef):
            cut.append((rid, guard, value))
            note = "a call whose branches are not followed"
        elif len(kept) >= rr.max_paths:
            cut.append((rid, guard, value))
            note = f"more than {rr.max_paths} paths"
        else:
            kept.append((rid, guard, value))
            continue
        if note not in causes:
            causes.append(note)

    guards = [g for _, g, _ in kept] + [g for _, g, _ in cut] \
        + [g for g, _, _ in raise_pieces]
    try:
        shares = _shares(guards, axes, symbols, rr)
    except _NotExact as exc:
        return _whole_remainder(f"not measured: {exc}", axes, others)
    nk, nc = len(kept), len(cut)
    impossible = [i for i in range(len(guards)) if not shares.possible[i]]
    dropped += sum(1 for i in impossible if i < nk + nc)

    none_cases = _none_cases(axes)

    def overall(i: int) -> Any:
        return shares.mass[i]

    refused = tuple(
        Refused(g, e, _clamp(_number(overall(nk + nc + j))),
                shares.error[nk + nc + j], w)
        for j, (g, e, w) in enumerate(raise_pieces)
        if shares.possible[nk + nc + j])
    refused_mass = sum((overall(nk + nc + j)
                        for j in range(len(raise_pieces))), sympy.Integer(0))
    accepted = 1 - refused_mass
    if _number(accepted) <= 0.0:
        return Partition((PathRegion(REMAINDER, 1.0, 0.0,
                                     "every input is refused", sympy.false,
                                     None),),
                         refused, axes, others, dropped, none_cases)
    regions: list[Region] = []
    for i, (rid, guard, value) in enumerate(kept):
        if not shares.possible[i]:
            continue
        w = _number(overall(i) / accepted)
        err = shares.error[i] / _number(accepted)
        regions.append(PathRegion(rid, _clamp(w), err, str(guard), guard,
                                  value))
    rest = sum((overall(nk + j) for j in range(nc)), sympy.Integer(0))
    rest_error = math.sqrt(
        sum(shares.error[nk + j] ** 2 for j in range(nc)))
    rest_guard = sympy.Or(*[g for _, g, _ in cut])
    regions.append(PathRegion(
        REMAINDER, _clamp(_number(rest / accepted)),
        rest_error / _number(accepted),
        "; ".join(causes) if causes else "every path enumerated",
        rest_guard, None))
    return Partition(tuple(regions), refused, axes, others, dropped,
                     none_cases)


def regions_of(fn: Callable[..., Any],
               domain: Mapping[str, Any] | None = None,
               rules: Rules = Rules()) -> tuple[Region, ...]:
    """The returning regions of `fn` with their guards, then the
    remainder; the weights sum to 1."""
    return partition(fn, domain, rules).regions


def refused_of(fn: Callable[..., Any],
               domain: Mapping[str, Any] | None = None,
               rules: Rules = Rules()) -> tuple[Refused, ...]:
    """The inputs of `fn` on which a path ends in a raise."""
    return partition(fn, domain, rules).refused


# Draws and location


def draw(fn: Callable[..., Any], domain: Mapping[str, Any] | None,
         n: int, seed: int,
         rules: Rules = Rules()) -> tuple[dict[str, Any], ...]:
    """`n` seeded draws from mu, each a mapping from parameter name to
    value, real values only: an Optional parameter is never None.
    Parameters with no measure (text, collections) are not in the
    draws."""
    if n < 0:
        raise ValueError("a number of draws is never negative")
    rr = region_rules(rules)
    axes, _ = _axes(fn, _analyze(fn), domain, rr)
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        point: dict[str, Any] = {}
        for axis in axes:
            point[axis.name] = axis.sample(rng)
        out.append(point)
    return tuple(out)


def _holds(guard: Any, point: Mapping[str, Any]) -> bool:
    if guard is sympy.true:
        return True
    if guard is sympy.false:
        return False
    values = {}
    for s in guard.free_symbols:
        if str(s) not in point:
            raise ValueError(f"the point gives no value for {s}")
        values[s] = _exact(point[str(s)])
    return _truth(guard.xreplace(values))


def locate(regions: Sequence[Region],
           point: Mapping[str, Any]) -> Region | NoneCase | None:
    """The region `point` falls in, decided from the guards: a
    returning region, the remainder, or None when the point is refused
    input. A point with None for a parameter is in that parameter's None
    case, returned as a `NoneCase` (the first such parameter in the
    point's order)."""
    for name, v in point.items():
        if v is None:
            return NoneCase(name)
    remainder = next((r for r in regions if r.id == REMAINDER), None)
    for r in regions:
        if r.id != REMAINDER and isinstance(r, PathRegion) \
                and _holds(r.guard, point):
            return r
    if remainder is not None and _holds(
            getattr(remainder, "guard", sympy.true), point):
        return remainder
    return None
