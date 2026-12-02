# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Corroborating a derive verdict against the REAL function.

Derive attests two things at once: the mathematics is correct AND the
implementation reflects it. So a derive verdict is only trusted once it
is checked against the actual callable, never the internal (possibly
corrupt) residual:

- a `disproven` must REPRODUCE: a concrete, in-domain, assumption-
  respecting counterexample where the original function genuinely
  violates the claim. Reproduced -> `falsified`; not reproduced -> the
  verdict downgrades to `unknown`, with
  `meta["mathema.corroboration"] = "uncorroborated"` and an engine-bug
  note (a symbolic sign error, e.g. sympy's `is_nonnegative`
  mis-signing an interval, must neither assert the falsification nor
  hide that it was claimed). When the difference is known to exist in
  exact arithmetic and the executed code was compared exactly at the
  point that shows it, floating point simply does not reproduce it:
  `meta["mathema.corroboration_reason"] = "exact arithmetic only"`, and
  the note says that instead of naming an engine bug.
- a `proven` is exact in real arithmetic and says nothing about the
  float computation. That is a claim of its own, the `<name>[float]`
  companion a derive proof spawns (gates._float_companion): the sweep
  below executes the relation against the real code at the domain's
  corners and sampled interior points, and a raise, a NaN, or an inf or
  a precision loss where the relation fails falsifies the companion,
  never the proof. An unbounded direction runs to the claim's declared
  `pseudo_infinity`, else to a large sampled magnitude.

Every dependency is injected, evaluator, sampler, in-domain predicate,
corner points, so the engine has no hidden coupling.
"""
import math
import random
from dataclasses import dataclass, field
from typing import Callable

from ._sampling import _RNG_SEED

_CORROBORATION_BUDGET = 40
#: why a disproof is uncorroborated when the executed code, compared
#: exactly where the exact difference is, agrees with the claim
EXACT_ARITHMETIC_ONLY = "exact arithmetic only"
#: the note an exact-arithmetic-only disproof carries
EXACT_ARITHMETIC_ONLY_NOTE = ("the difference exists in exact arithmetic "
                              "and floating point does not reproduce it")
#: why a family's disproof is uncorroborated when it named no point a
#: run of the code fails at
NO_WITNESS = "the family gave no witness"  # :draft
#: why a family's disproof is uncorroborated when its counterexample is
#: text that no run of the code by mathema stands behind
WITNESS_NOT_RUN = "the family's counterexample was not run"  # :draft
_PERTURBATIONS = (1e-6, -1e-6, 1e-3, -1e-3, 1e-9, -1e-9)


@dataclass
class Corroboration:
    """A disproof-corroboration search outcome: `point` is a concrete
    counterexample when one reproduced (else None), `checked` how many
    candidates were evaluated, `seeded` whether the disproof's own
    witness guided the find (route tag probe:semi_analytical)."""
    point: dict | None
    checked: int = 0
    seeded: bool = False
    reason: str = ""


@dataclass
class StabilitySweep:
    """A float sweep's outcome: `fragile_point` is the first in-domain
    point where the computation breaks (else None), `detail` naming
    the failure, `checked` how many in-domain points were executed,
    `in_flight` the point being executed when the sweep was cut short
    (a wall-clock cap), else None, and `undecided` how many points the
    claim's own side had no value at, the first with its reason."""
    fragile_point: dict | None = field(default=None)
    detail: str = ""
    checked: int = 0
    in_flight: dict | None = None
    undecided: int = 0
    undecided_point: dict | None = None
    undecided_detail: str = ""


def witness_was_run(meta: "dict | None", by_core: bool) -> bool:
    """Intent:
        Whether a family's disproof carries a witness mathema executed:
        the route that returned it is mathema's own (`by_core`) and its
        meta records the run, `mathema.witness_executed` or a
        `reproduced` corroboration. A package's meta saying so is the
        package's word, not a run.
    """
    meta = meta or {}
    return by_core and bool(meta.get("mathema.witness_executed")
                            or meta.get("mathema.corroboration") == "reproduced")


def unrun_witness_meta(meta: "dict | None") -> dict:
    """Intent:
        `meta` with the uncorroborated flag and `WITNESS_NOT_RUN` as its
        reason, its own claims of a run removed.
    """
    kept = {k: v for k, v in (meta or {}).items()
            if k not in ("mathema.witness_executed", "mathema.corroboration")}
    return {**kept, "mathema.corroboration": "uncorroborated",
            "mathema.corroboration_reason": WITNESS_NOT_RUN}


def _is_truth_value(v) -> bool:
    """Whether `v` is a bool (Python's or numpy's), a member of a bool
    domain rather than a number to perturb."""
    return isinstance(v, bool) or type(v).__name__ == "bool_"


def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


_ULP_STEPS = 4


def _ulp_neighbours(base: dict) -> list[dict]:
    """Intent:
        The floats within `_ULP_STEPS` ulps of a witness: for each step
        k, every coordinate moved k ulps down, then k ulps up, then each
        coordinate moved alone. An exact witness (an irrational root)
        rounds to one float, and the claim can break at a neighbour
        while holding at that float.
    """
    out: list[dict] = []
    for k in range(1, _ULP_STEPS + 1):
        for direction in (-math.inf, math.inf):
            def step(v, d=direction, k=k):
                for _ in range(k):
                    v = math.nextafter(v, d)
                return v
            out.append({n: step(v) for n, v in base.items()})
            if len(base) > 1:
                for n in base:
                    out.append({**base, n: step(base[n])})
    return out


def _seed_points(witness: dict | None, names: list[str]) -> list[dict]:
    """Intent:
        The candidates to try FIRST when reproducing a disproof: the
        exact witness derive supplied, the floats a few ulps either side
        of it, then small perturbations of it,
        so a narrow failure region reproduces cheaply before blind
        sampling.

    Notes:
        Numeric witness coordinates are used and perturbed; any other
        coordinate (a bool, a sequence parameter's list, a language's
        member, a record) is carried into every seed unchanged; a coordinate
        absent from the witness is left to the sampler. Empty witness
        -> [].
    """
    if not witness:
        return []
    base = {n: float(witness[n]) for n in names
            if n in witness and not isinstance(witness[n], (list, tuple))
            and not _is_truth_value(witness[n]) and _is_number(witness[n])}
    fixed = {n: (list(witness[n]) if isinstance(witness[n], (list, tuple))
                 else witness[n])
             for n in names if n in witness and n not in base}
    if not base and not fixed:
        return []
    points = [{**fixed, **base}]
    if base:
        points.extend({**fixed, **pt} for pt in _ulp_neighbours(base))
        for delta in _PERTURBATIONS:
            points.append({**fixed, **{n: base[n] * (1.0 + delta) + delta
                                       for n in base}})
    return points


def corroborate_disproof(evaluate: Callable[[dict], "bool | None"],
                         names: list[str], *, sample: Callable,
                         admits: Callable[[dict], bool],
                         witness: dict | None = None,
                         budget: int = _CORROBORATION_BUDGET) -> Corroboration:
    """Intent:
        Search for a concrete point where the ORIGINAL claim genuinely
        fails, corroborating a derive `disproven`. `evaluate(point)`:
        True = holds, False = fails (a real counterexample), None =
        can't tell. Seeds (the witness and its perturbations) first,
        then a blind `sample`d sweep; every candidate passes `admits`.

    Notes:
        `point` None -> nothing reproduced in `budget` ->
        `falsified:uncorroborated`. `seeded` marks a seed-guided find.
    """
    checked = 0
    seeds = _seed_points(witness, names)
    for point in seeds:
        if not admits(point):
            continue
        checked += 1
        if evaluate(point) is False:
            return Corroboration(point, checked, seeded=True,
                                 reason="reproduced from the analytical seed")
    rng = random.Random(_RNG_SEED)
    for _ in range(budget):
        point = {n: sample(n, rng) for n in names}
        if not admits(point):
            continue
        checked += 1
        if evaluate(point) is False:
            return Corroboration(point, checked, seeded=bool(seeds),
                                 reason="reproduced by sampling")
    return Corroboration(None, checked, seeded=bool(seeds),
                         reason="no in-domain counterexample reproduced")


#: what `probe_finite` returns at a point that says nothing either way
#: (the claim's own evaluation failed there): neither a failure nor an
#: agreement, so it is not counted among the executed points
INCONCLUSIVE = "<inconclusive>"


class Undecided(str):
    """What `probe_finite` returns at a point where the claim's own side
    has no value, exact or float: the reason, as text. Not counted among
    the executed points, and the line cannot hold while one stands."""


def sweep_stability(probe_finite: Callable[[dict], "str | None"],
                    names: list[str], *, sample: Callable, corners: list,
                    admits: Callable[[dict], bool],
                    budget: int = _CORROBORATION_BUDGET,
                    progress: "StabilitySweep | None" = None) -> StabilitySweep:
    """Intent:
        Execute a claim's relation against the real code
        across the declared domain: the corners first (where a
        division, sqrt, log or exp breaks in float), then `budget`
        sampled interior points. `probe_finite(point)` returns a failure
        description (a raise, a NaN, or an inf or a deviation past a
        magnitude-scaled tolerance where the relation fails), None
        when the code agrees with the relation there, or `INCONCLUSIVE`
        when the point says nothing, which is not counted.

    Notes:
        Returns the first fragile point (one real break falsifies,
        since the claim promised the code holds there). `progress`,
        when passed, is updated in place as the sweep runs, so a caller
        that cuts the sweep short with a wall-clock cap still knows how
        far it got and which point was executing.
    """
    out = progress if progress is not None else StabilitySweep()
    rng = random.Random(_RNG_SEED)
    interior = [{n: sample(n, rng) for n in names} for _ in range(budget)]
    for point in list(corners) + interior:
        if not admits(point):
            continue
        out.in_flight = point
        detail = probe_finite(point)
        out.in_flight = None
        if detail is INCONCLUSIVE:
            continue
        if isinstance(detail, Undecided):
            if out.undecided_point is None:
                out.undecided_point, out.undecided_detail = point, str(detail)
            out.undecided += 1
            continue
        out.checked += 1
        if detail is not None:
            out.fragile_point, out.detail = point, detail
            return out
    return out
