# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The three badges: implementation, intent, clarity.

Three orthogonal measures of a codebase, each 0-100:

- IMPLEMENTATION (code layer): the raw line ratio of `impl_coverage`,
  how many statements a test, a probe, or a derive proof exercised. A
  physical ratio, so it is neither averaged nor centrality-weighted.
- INTENT (spec layer): `docstring.docstring_sync`, how much of what each
  function's docstring states is actually claimed and verified.
- CLARITY (behaviour layer): how much is KNOWN about a
  function's behaviour, an information score, not a pass-rate. A
  falsified claim COUNTS (you now know it fails there); correctness is a
  separate question, surfaced by the falsification list.

The two per-function-quality scores (intent, clarity) roll up to the
repo by a CENTRALITY-WEIGHTED mean (`centrality.centrality_weights`): a
function the rest of the codebase depends on counts for more than a leaf.
The overall/health number is the AREA of the triangle the three scores
span on spokes 120 degrees apart, `(ab + bc + ca) / 3` on 0-1 fractions.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from datetime import date

# The clarity ALGORITHM is versioned like a route: an open string, so a
# score is only ever compared against one computed the same way. A
# calibration change (the constants below) bumps the minor (@1.1); a
# structural change (a dimension added or removed, an entailment changed)
# bumps the major (@2). ci_snapshot records it beside the score.
CLARITY_ALGO = "entropy-dimensions@1.4"

#: The date by which repo clarity is pooled bits, `1 - sum(w * left) /
#: sum(w * bits)` over every source of every function, the rule
#: `repo_clarity_aspects` rolls each aspect up by. Until then repo
#: clarity is a centrality-weighted mean of function scores, so the five
#: rolled-up aspects do not roll up exactly into it.
POOLED_REPO_CLARITY_BY = date(2026, 12, 22)

# The @1 constants, one labelled set so a recalibration is a new set plus a
# version bump and past scores stay reproducible. Every number is the a-
# priori ENTROPY (nominal bits) of one source, or a fraction of a source a
# mechanism eliminates. These are principled placeholders; calibration
# against real repositories is future work.
_BITS: dict[str, float] = {
    # identity: the map, plus one region's worth per branch it splits into
    "graph": 1.0, "region": 0.4,
    # form: the relational shape (the output envelope is _EXTENT_BITS)
    "shape_branched": 1.0, "shape_flat": 0.4,
    # domain: what each parameter accepts. A parameter guarded other
    # than to a set has a real, implementation-specific boundary; any
    # other costs what is left unknown about the inputs it takes, read
    # from the domain the checks complete for it, a guard to a set and
    # an enforce_domain() guard included (conjecture.parameter_domains):
    # nothing stated, a type alone (a language naming the whole type
    # adds nothing), a narrower language by its level, a bounded range
    # or a refined language, a finite set of k values (log2(k)/10, capped,
    # and cleared outright by an exhaustive proof), and the absence an
    # Optional annotation admits as a source of its own
    "domain_guarded": 1.0, "domain_unannotated": 1.5, "domain_type": 1.0,
    "domain_alphabet": 0.8, "domain_predicate": 0.6, "domain_refined": 0.4,
    "domain_bounded": 0.4, "domain_finite_cap": 0.3, "domain_absence": 0.5,
    # safety families, scaled to whether the hazard can actually occur
    "safety_pure": 0.15, "safety_impure": 0.8,
    "safety_numeric": 0.2, "safety_numeric_loop": 0.4,
    "safety_seq": 0.4, "safety_str": 1.0,
    # failure: a raise site, and a call into another function, whose
    # hazard only that callee's own recorded definedness evidence reduces
    "raise": 0.5, "hazard_call": 2.0,
    # structural (examine-route) facts the code exhibits without a declared
    # claim: visible purity, an unguarded signature. Weaker than a verified
    # examine, so they lift the floor without reaching a claim's credit.
    "base_pure": 0.60, "base_impure": 0.10, "base_domain_soft": 0.30,
    "base_safety": 0.30, "base_arbitrary_input": 0.20,
}
# form: the output envelope, by return kind
_EXTENT_BITS: dict[str, float] = {
    "none": 0.0, "scalar": 1.0, "sequence": 1.5, "matrix": 2.0,
    "mapping": 1.5, "bool": 0.5}
# how much of a source a verdict eliminates. proven is whole-domain; a holds
# is graded by MECHANISM (a structured probe leaves less unsampled surface,
# so less residual entropy, than random sampling); a WITNESSED falsification
# is knowledge (an uncorroborated disproof is already `unknown`, scoring 0)
_PROVEN_STRENGTH = 1.0
# every point of a finite region run in float64 with some point decided
# there only: nothing untried, a difference below the stated delta unseen
_WITHIN_FLOAT64_STRENGTH = 0.95
_FALSIFIED_STRENGTH = 0.85
_HOLDS_STRENGTH: dict[str, float] = {
    "examine": 0.90, "derive": 0.90, "probe:semi_analytical": 0.85,
    "probe:algorithmic": 0.80, "probe:minimal_example": 0.78, "probe": 0.60}
_HOLDS_DEFAULT = 0.60
# the share of its whole-domain credit a claim earns over the part of the
# domain it does not cover, so every claim earns something: a claim
# covering a share s earns s + _CLAIM_FLOOR * (1 - s)
_CLAIM_FLOOR = 0.1

_IDENTITY_KINDS = frozenset({"value_identity", "equivalence", "closed_form",
                             "roundtrip"})

# the realization families the clarity metric models, mapped to the source
# each reduces. Some are checked under names not in routes.SAFETY_PREDICATES
# (is_numerically_stable), and several near-siblings collapse onto one
# source (extremity is a representation hazard, empty is a missing one).
_SAFETY_SOURCE = {
    "is_state_safe": "is_state_safe",
    "is_deterministic": "is_deterministic",
    "is_reproducible": "is_deterministic",
    "is_numerically_stable": "is_numerically_stable",
    "is_representation_safe": "is_representation_safe",
    "is_pole_safe": "is_representation_safe",
    "is_missing_safe": "is_missing_safe",
    "is_empty_safe": "is_missing_safe",
    "is_language_defined": "is_arbitrary_input_safe",
    # the computation-safety hierarchy's new members credit existing
    # sources: an overflow is a representation hazard, a recursion limit
    # an accidental crash. The roll-ups and the unadjudicated families
    # credit nothing themselves (see _NO_SOURCE).
    "is_overflow_safe": "is_representation_safe",
    "is_recursion_safe": "is_arbitrary_input_safe",
}
# families a claim may state that reduce no source: a call's hazard is
# read from the callee's own record, not from a check at the call site
# (is_library_safe); a roll-up's children credit their own sources
# (is_computation_safe, is_repeatable); and a family this release does
# not adjudicate settles nothing (the reserved families,
# claim_families.RESERVED_FAMILIES)
_NO_SOURCE = frozenset({
    "is_library_safe",
    "is_computation_safe", "is_repeatable",
    "is_precision_safe", "is_order_invariant", "is_concurrency_safe",
    "is_representation_consistent"})


def _strength(verdict: str, route: str, n: "int | None" = None) -> float:
    """How much of a source's entropy this verdict, reached by this
    mechanism, eliminates. See the @1 constants above. A holds reached
    by a subroute with no grade of its own (`derive:extensive`,
    `probe:counterfactual`) is graded as the route it refines. A holds
    from random sampling over `n` failure-free draws is scaled by
    `1 - 3/n`: at 95% confidence, n draws without a failure leave up to
    3/n of what they sample possibly failing (the rule of three)."""
    from .records import classify_verdict
    v = classify_verdict(verdict or "")
    if v == "proven":
        if (route or "").endswith(":within_float64"):
            return _WITHIN_FLOAT64_STRENGTH
        return _PROVEN_STRENGTH
    if v == "falsified":
        return _FALSIFIED_STRENGTH
    if v == "holds":
        sampled = (route or "probe") == "probe"
        route = route or "probe"
        while route not in _HOLDS_STRENGTH and ":" in route:
            route = route.rsplit(":", 1)[0]
        strength = _HOLDS_STRENGTH.get(route, _HOLDS_DEFAULT)
        if sampled and isinstance(n, int) and n > 0:
            strength *= max(0.0, 1.0 - 3.0 / n)
        return strength
    return 0.0


def _claim_kind(name: str, statement: str) -> str:
    """Classify a claim into a behavioural KIND, from its name aspect
    first, then its statement shape. Cheap: string inspection only, no
    lift, so the badge stays CI-fast."""
    from .families import claim_aspect, claim_base_name
    from .matrices import PROPERTIES as _MATRIX
    stmt = statement or ""
    if stmt.startswith("raises(") or " raises(" in stmt:
        return "partiality"
    base = claim_base_name(name or "")
    aspect = claim_aspect(name or "")[0]
    if aspect in ("monotonicity", "shape", "symmetry"):
        return aspect
    if base in _MATRIX:
        return "structure"
    if base in ("is_sorted_output", "output_never_none", "preserves_length",
                "preserves_type", "is_permutation_of_input"):
        return "invariant"
    if base in ("returns_in_range", "bounded_lower", "bounded_upper"):
        return "bound"
    if base == "equivalent_to_core":
        return "equivalence"
    if base == "roundtrips_with":
        return "roundtrip"
    if base == "closed_form":
        return "closed_form"
    if base == "idempotent":
        return "idempotent"
    if base in ("is_defined", "excluded_outside_domain"):
        return "definedness"
    relation = _statement_relation(stmt)
    if relation == "=:=" or " equiv " in stmt:
        return "equivalence"
    if relation in ("==", "~="):
        return "value_identity"
    if relation in ("<=", ">=", "<", ">"):
        return "bound"
    return "relation"


def _statement_relation(statement: str) -> str | None:
    """Intent:
        The canonical relation of a claim statement (`==`, `~=`,
        `=:=`, `<=`, ...), as the claim grammar parses it: the
        quantifier and `let` prefixes are set aside and a bare `=`
        reads as `==`. A chained ordering reports its first link's
        relation. None when the statement has no relation the grammar
        recognises.
    """
    from .conjecture import claim
    try:
        return claim(statement, name="clarity").relation
    except Exception:
        return None


@dataclass(frozen=True)
class _ParamDomain:
    """What is known about one parameter's inputs: its name, the bits
    its completed domain leaves (`domain_bits`), whether a guard in the
    body bounds it, whether an Optional annotation admits its absence,
    whether its domain is a finite set, how many members that set
    has (0 when it is not finite), and the `_clarity_reach.Universe` a
    claim's share of it is counted in."""
    name: str
    bits: float
    guarded: bool = False
    optional: bool = False
    finite: bool = False
    points: int = 0
    # what the domain holds, for counting the share a claim covers
    universe: "object" = field(default=None, compare=False)


def _whole_type_language(language) -> bool:
    """Whether a string language admits every string the hazard corpus
    holds, which is a language naming the whole type rather than a
    narrower one."""
    from .languages import STRING_HAZARDS
    try:
        return getattr(language, "kind", "") == "string" and all(
            language.contains(h.value) for h in STRING_HAZARDS)
    except Exception:
        return False


def domain_bits(bound, annotated: bool) -> "tuple[float, bool]":
    """Intent:
        `(bits, finite)`: the a-priori entropy of one parameter's inputs
        read from its completed domain, on the scale in `_BITS`:
        nothing known (no annotation and no bound) 1.5; a type alone
        (`float`, `: str`, a bare `Z`, a language admitting every
        string) 1.0; a narrower language by its level, an alphabet 0.8,
        a predicate, regular or schema language 0.6, a refined one 0.4;
        a bounded number range 0.4; a finite set of k values
        min(0.3, log2(k) / 10). `finite` says the domain is a finite
        set, which an exhaustive proof over the function's own domain
        clears entirely.
    """
    bits, finite, _points = _domain_reading(bound, annotated)
    return bits, finite


def _domain_reading(bound, annotated: bool) -> "tuple[float, bool, frozenset]":
    """Intent:
        `(bits, finite, members)`: `domain_bits` plus the members of
        a finite domain, empty for one that is not finite.
    """
    import math

    from .domain import Domain, LanguageRef, _is_enumerated, is_sentinel
    C = _BITS

    def finite_bits(members) -> tuple:
        k = len(members)
        return ((min(C["domain_finite_cap"], math.log2(k) / 10) if k > 1
                 else 0.0), True, frozenset(members))

    if bound is None:
        return (C["domain_type"] if annotated else C["domain_unannotated"]), False, frozenset()
    if isinstance(bound, frozenset):
        return finite_bits({v for v in bound if not is_sentinel(v)})
    if isinstance(bound, str):
        return C["domain_type"], False, frozenset()
    if isinstance(bound, Domain):
        if bound.base_type == "L":
            refs = [p for p in bound.pieces if isinstance(p, LanguageRef)]
            if any(ref.refinements for ref in refs):
                return C["domain_refined"], False, frozenset()
            from .languages import resolve
            levels = set()
            for ref in refs:
                try:
                    language, _source = resolve(ref)
                except Exception:
                    return C["domain_type"], False, frozenset()
                if getattr(language, "level", "") == "finite":
                    members = language.members(1024)
                    if members is not None:
                        return finite_bits(set(members))
                if _whole_type_language(language):
                    return C["domain_type"], False, frozenset()
                levels.add(getattr(language, "level", "predicate"))
            if not levels:
                return C["domain_type"], False, frozenset()
            if levels == {"alphabet"}:
                return C["domain_alphabet"], False, frozenset()
            return C["domain_predicate"], False, frozenset()
        if _is_enumerated(bound) and not bound.dims:
            return finite_bits({v for p in bound.pieces for v in p
                                if not is_sentinel(v)})
        pieces = [p for p in bound.pieces
                  if not (isinstance(p, frozenset) and all(is_sentinel(v) for v in p))]
        if pieces and all(isinstance(p, tuple) and not isinstance(p, frozenset)
                          and all(math.isfinite(float(v)) for v in p[:2])
                          for p in pieces):
            return C["domain_bounded"], False, frozenset()
        return C["domain_type"], False, frozenset()
    if isinstance(bound, tuple):
        try:
            if all(math.isfinite(float(v)) for v in bound[:2]):
                return C["domain_bounded"], False, frozenset()
        except (TypeError, ValueError):
            pass
        return C["domain_type"], False, frozenset()
    return C["domain_type"], False, frozenset()


@dataclass(frozen=True)
class _Profile:
    """The structural + hazard surface behind a function's clarity: the
    shape from `analyze_source` (no lift), and each callee with the
    evidence its own record holds."""
    params: tuple = ()            # kinds: scalar / sequence / matrix / string
    guarded: int = 0             # parameters with a real accept/reject boundary
    domains: tuple = ()          # one _ParamDomain per parameter, in order
    cx: int = 0                  # decision points (the branch surface)
    output: str = "scalar"
    numeric: bool = False
    loops: int = 0
    pure: bool = True
    str_params: int = 0
    n_raises: int = 0
    # each function called, by dotted key, with the share of the call's
    # hazard its own recorded definedness evidence removes
    callees: tuple = ()


def _callee_evidence(entry: dict) -> float:
    """Intent:
        The share of a call's hazard the callee's own record removes:
        the strongest settled definedness row it holds (an `is_defined`
        row, bare or a restriction, or a `raises` row), or an identity
        over its whole domain, which gives a value at every input. Proven removes
        it all; a holds removes what a holds removes of any source, by
        mechanism; a row accepted as trusted counts as a holds, never as
        proven. Anything else (no record, a bound, an unsettled or
        falsified row) removes nothing.
    """
    from .conjecture import region_row_kind
    from .records import classify_verdict
    best = 0.0
    for row in (entry or {}).get("claims") or []:
        if not isinstance(row, dict):
            continue
        meta = row.get("meta") or {}
        if meta.get("mathema.companion_of") or \
                meta.get("mathema.corroboration") == "uncorroborated":
            continue
        statement = str(row.get("statement") or row.get("law") or "")
        if region_row_kind(row.get("name")) != "is_defined" and not (
                statement.startswith("raises(") or " raises(" in statement) \
                and not _whole_domain_identity(row.get("name") or "", statement):
            continue
        accepted = row.get("accepted") or {}
        verdict = classify_verdict(row.get("verdict") or "")
        if accepted.get("as") == "trusted" and not accepted.get("stale"):
            strength = _HOLDS_DEFAULT if verdict in ("proven", "holds") \
                else 0.0
        elif verdict in ("proven", "holds"):
            strength = _strength(verdict, row.get("route") or "", row.get("n"))
        else:
            strength = 0.0
        best = max(best, strength)
    return best


def _whole_domain_identity(name: str, statement: str) -> bool:
    """Whether a row states what a function computes (an identity, an
    equivalence, a closed form) over every input, binding no parameter
    to a narrower set."""
    return _claim_kind(name, statement) in _IDENTITY_KINDS and \
        not _claim_bindings(statement)


def _decorator_only_calls(fn, facts) -> frozenset:
    """Intent:
        The dotted keys of the calls `fn`'s source makes only in its
        decorators (`@enforce_domain({...})`), resolved through `fn`'s
        import aliases. A decorator runs when the function is defined,
        so it is not a call the body makes.
    """
    import ast

    from .compendium import _alias_origins

    def names(nodes) -> set:
        found = set()
        for root in nodes:
            for node in ast.walk(root):
                if isinstance(node, ast.Call):
                    try:
                        found.add(ast.unparse(node.func))
                    except Exception:
                        continue
        return found

    tree = getattr(facts, "tree", None)
    fdef = next((n for n in ast.walk(tree) if isinstance(
        n, (ast.FunctionDef, ast.AsyncFunctionDef))), None) if tree else None
    if fdef is None or not fdef.decorator_list:
        return frozenset()
    only = names(fdef.decorator_list) - names(fdef.body)
    origin = _alias_origins(fn, facts)
    out = set()
    for name in only:
        head, dot, rest = name.partition(".")
        base = origin.get(head)
        if base is not None:
            out.add(f"{base}.{rest}" if dot else base)
    return frozenset(out)


def _callees(fn, facts, root: str, store: dict,
             library_keys: "frozenset | None" = None) -> tuple:
    """Intent:
        `((key, evidence), ...)` for each function `fn` calls, once per
        callee: a project function or a library function, resolved
        through `fn`'s import aliases (`compendium.resolved_calls`),
        with `_callee_evidence` of its record in `store`. A builtin, a
        method on a local value, and a standard-library function no
        library claims file states rows for are left out.
    """
    import sys

    from .compendium import load_library_claims, resolved_calls
    stdlib: frozenset = getattr(sys, "stdlib_module_names", frozenset())
    if library_keys is None:
        library_keys = frozenset(load_library_claims(root))
    decorators = _decorator_only_calls(fn, facts)
    out = []
    for key in resolved_calls(fn, facts):
        head = key.split(".")[0]
        if key not in library_keys and (head in stdlib or head == "builtins"):
            continue
        if key in decorators:
            continue
        entry = (store.get(key) or {}).get("entry") or {}
        out.append((key, _callee_evidence(entry)))
    return tuple(out)


def _clarity_profile(fn, facts=None, root: str = ".",
                     store: "dict | None" = None,
                     library_keys: "frozenset | None" = None
                     ) -> _Profile | None:
    """Assemble a function's `_Profile`, or None when its source is
    unavailable (a builtin, a C extension): nothing to characterise
    structurally, so it leaves the clarity roll-up rather than scoring 0.
    `store` is the verified store the callees' evidence is read from
    (loaded from `root` when None)."""
    import ast
    import warnings
    if fn is None:
        return None
    try:
        if facts is None:
            from .analysis import effective_facts
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                facts = effective_facts(fn)
    except Exception:
        return None
    tree = getattr(facts, "tree", None)
    if tree is None:
        return None
    cx = n_raises = 0
    numeric = False
    stating = _domain_stating_guards(facts)
    for node in ast.walk(tree):
        if id(node) in stating:
            continue
        if isinstance(node, ast.Raise):
            n_raises += 1
        elif isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor,
                               ast.While, ast.ExceptHandler)):
            cx += 1
        elif isinstance(node, ast.comprehension):
            cx += len(node.ifs)
        elif isinstance(node, ast.BoolOp):
            cx += len(node.values) - 1
        elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                          ast.Mod, ast.Pow, ast.MatMult)):
            numeric = True
    params = [p for p in getattr(facts, "params", []) if p not in ("self", "cls")]
    kinds = getattr(facts, "param_kinds", {}) or {}
    guards = getattr(facts, "guards", {}) or {}
    try:
        from .hazards import _string_input_params
        str_params = set(_string_input_params(facts))
    except Exception:
        str_params = set()
    # a vector, matrix or table whose runtime type the signature names
    # scores as the sequence it is sampled as
    param_kinds = tuple("string" if p in str_params
                        else "sequence" if kinds.get(p) in ("vec", "mat",
                                                            "table")
                        else kinds.get(p, "scalar")
                        for p in params)
    domains = _param_domains(fn, facts, params, guards)
    guarded = sum(1 for d in domains if d.guarded)
    # a string parameter whose domain is a finite set admits no
    # arbitrary text, so it carries no arbitrary-input source
    finite = {d.name for d in domains if d.finite}
    if store is None:
        from .spec import load_verified
        store = load_verified(root)
    try:
        callees = _callees(fn, facts, root, store, library_keys)
    except Exception:
        callees = ()
    return _Profile(
        params=param_kinds, guarded=guarded, domains=domains, cx=cx,
        output=getattr(facts, "returns_kind", "scalar") or "none",
        numeric=numeric, loops=len(getattr(facts, "loops", []) or []),
        pure=bool(getattr(facts, "is_pure", True)),
        str_params=len(str_params - finite), n_raises=n_raises,
        callees=callees)


def _domain_stating_guards(facts) -> set:
    """Intent:
        The ids of the AST nodes of each guard that states a parameter's
        domain (`if side not in {"buy", "sell"}: raise ValueError(side)`,
        whose body only raises): the `if` and its raise. Such a guard is
        the parameter's domain, charged as that domain, not as a branch
        and a raise site of its own.
    """
    import ast

    from .hazards import finite_guards
    out: set = set()
    try:
        guards = finite_guards(facts)
    except Exception:
        return out
    for _param, _values, node in guards:
        if node.orelse or not all(isinstance(s, ast.Raise) for s in node.body):
            continue
        out.add(id(node))
        out.update(id(s) for s in node.body)
    return out


def _param_domains(fn, facts, params: list, guards: dict) -> tuple:
    """One `_ParamDomain` per parameter: the bits of the domain the
    checks complete for it (`conjecture.parameter_domains`, the one
    reading), whether a guard bounds it, whether its annotation admits
    absence, whether it is a finite set. A guard to a set and an
    `enforce_domain()` guard state the parameter's domain, so the
    parameter is charged by that domain rather than as a guard
    boundary."""
    import warnings

    from .conjecture import parameter_domains
    from .hazards import _annotated_params, finite_guard_sets
    from .types import missing_policy_from_signature
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            completed = parameter_domains(fn, facts)
    except Exception:
        completed = {}
    try:
        annotated = _annotated_params(facts)
    except Exception:
        annotated = set()
    try:
        policy = missing_policy_from_signature(fn)
    except Exception:
        policy = {}
    try:
        stated = set(finite_guard_sets(facts))
    except Exception:
        stated = set()
    stated |= set(getattr(fn, "__mathema_enforced_domain__", None) or ())
    from ._clarity_reach import universe
    kinds = getattr(facts, "param_kinds", {}) or {}
    out = []
    for p in params:
        bound = completed.get(p)
        bits, finite, members = _domain_reading(
            bound, p in annotated or bound is not None)
        sig = policy.get(p)
        optional = bool(sig is not None and sig.annotated and sig.absent)
        guarded = p not in stated and guards.get(p) not in (None, "none")
        out.append(_ParamDomain(p, bits, guarded, optional, finite,
                                len(members),
                                universe(bound, kinds.get(p, "unknown"), members)))
    return tuple(out)


def _clarity_sources(p: _Profile) -> list:
    """The entropy sources of one function, `(dimension, bits, reducer)`.
    `reducer` names which claim group (or structural baseline) clears
    it; a call's reducer is `callee:<key>`, cleared only by that
    callee's own recorded evidence; an unguarded parameter's reducer is
    `domain_soft:<name>`, its absence `absence:<name>`. Every parameter
    starts at the bits of nothing known about it; what the function
    states (its annotation, a guard, `enforce_domain`) is the
    `stated:<name>` share, always cleared, and the rest is charged. See
    `_BITS`."""
    C = _BITS
    s: list = [("identity", C["graph"] + C["region"] * p.cx, "identity")]
    s.append(("form", _EXTENT_BITS.get(p.output, 1.0), "extent"))
    s.append(("form", C["shape_branched"] if p.cx else C["shape_flat"], "shape"))
    for d in p.domains:
        charged = C["domain_guarded"] if d.guarded else d.bits
        if charged < C["domain_unannotated"]:
            # what the function states (its annotation, a guard,
            # enforce_domain) is known
            s.append(("domain", C["domain_unannotated"] - charged,
                      f"stated:{d.name}"))
        if d.guarded:
            s.append(("domain", C["domain_guarded"], "domain"))
        elif d.bits > 0:
            s.append(("domain", d.bits, f"domain_soft:{d.name}"))
        if d.optional:
            s.append(("domain", C["domain_absence"], f"absence:{d.name}"))
    pur = C["safety_pure"] if p.pure else C["safety_impure"]
    s.append(("safety", pur, "safety:is_state_safe"))
    s.append(("safety", pur, "safety:is_deterministic"))
    if p.numeric:
        num = C["safety_numeric"] + C["safety_numeric_loop"] * p.loops
        s.append(("safety", num, "safety:is_numerically_stable"))
        s.append(("safety", num, "safety:is_representation_safe"))
    if any(k in ("sequence", "matrix") for k in p.params):
        s.append(("safety", C["safety_seq"], "safety:is_missing_safe"))
    for _ in range(p.str_params):
        s.append(("safety", C["safety_str"], "safety:is_arbitrary_input_safe"))
    for _ in range(p.n_raises):
        s.append(("failure", C["raise"], "raises"))
    for key, _evidence in p.callees:
        s.append(("failure", C["hazard_call"], f"callee:{key}"))
    return s


def _claim_bindings(statement: str) -> dict:
    """The domains a claim's own quantifier binds, by parameter, or `{}`
    when it binds none or does not parse."""
    from .conjecture import claim as _claim
    try:
        return dict(_claim(statement).domain or {})
    except Exception:
        return {}


def _region_on(bound, d: "_ParamDomain") -> tuple:
    """The region a claim's binding `bound` names on parameter `d`, with
    a binding that no count is made for (a language) read as the whole
    type when it is at least as wide as `d`'s own domain."""
    from ._clarity_reach import region
    reading = region(bound)
    if reading[0] == "narrower":
        try:
            wide = domain_bits(bound, True)[0] >= d.bits
        except Exception:
            wide = False
        return ("whole",) if wide else reading
    return reading


def _claim_share(bindings: dict, domains) -> float:
    """Intent:
        The share of the function's inputs a claim ranges over: for
        each parameter it binds, the share of that parameter's domain
        the binding covers, counted in the values the parameter's type
        holds (`_clarity_reach.share`), multiplied together. A claim
        binding nothing ranges over every input, a share of 1.
    """
    from ._clarity_reach import share
    out = 1.0
    for d in domains:
        if d.name in bindings and d.universe is not None:
            out *= share([_region_on(bindings[d.name], d)], d.universe)
    return out


def _scoped_credit(items, domains) -> float:
    """Intent:
        What a source's crediting claims, `[(strength, bindings), ...]`,
        establish of it together. The covered part is the strongest
        strength times share of any one claim, or, where the claims bind
        one parameter and nothing else, the strength each value of that
        parameter is covered at, averaged over its domain, so claims
        over different parts of one parameter add up. On top of it, a
        tenth (`_CLAIM_FLOOR`) of what the strongest claim would earn
        over the rest of the domain, counted once: one claim covering a
        share `s` earns `s + 0.1 * (1 - s)` of its whole-domain credit.
    """
    strongest = max((st for st, _b in items), default=0.0)
    covered = _covered_credit(items, domains)
    covered = _unit(covered)
    return _unit(covered + _CLAIM_FLOOR * max(0.0, strongest - covered))


def _covered_credit(items, domains) -> float:
    """The covered part of `_scoped_credit`, without its floor."""
    from ._clarity_reach import share
    best = max((st * _claim_share(b, domains) for st, b in items), default=0.0)
    names = {d.name for d in domains}
    for d in domains:
        if d.universe is None:
            continue
        single = [(st, _region_on(b[d.name], d) if d.name in b else ("whole",))
                  for st, b in items if set(b) & names <= {d.name}]
        if len(single) < 2:
            continue
        levels = sorted({st for st, _r in single}, reverse=True) + [0.0]
        credit = sum((hi - lo) * share([r for st, r in single if st >= hi],
                                       d.universe)
                     for hi, lo in zip(levels, levels[1:]))
        best = max(best, credit)
    return best


def _is_absence_row(row: dict) -> bool:
    """Whether a verified row states what the function does when a
    parameter is absent (`absent[x]`, a stated `absent(f, x) ...`
    policy, `is_absent_safe`), which speaks only about absence."""
    from .families import claim_base_name
    name = row.get("name") or ""
    policy = (row.get("meta") or {}).get("mathema.policy") or {}
    return policy.get("kind") == "absent" or (
        bool(name) and claim_base_name(name) in ("is_absent_safe", "absent"))


def _absence_reductions(verified_claims, profile: "_Profile", bump) -> None:
    """A verified absence row (`absent[x]`, a stated `absent(f, x) ...`
    policy, `is_absent_safe`) clears the absence source of the
    parameter it names, or of every Optional parameter for a row over
    the whole function."""
    optional = [d.name for d in profile.domains if d.optional]
    if not optional:
        return
    from .families import claim_base_name
    for row in verified_claims:
        name = row.get("name") or ""
        meta = row.get("meta") or {}
        policy = meta.get("mathema.policy") or {}
        strength = _strength(row.get("verdict") or "", row.get("route") or "",
                             row.get("n"))
        if strength <= 0:
            continue
        base = claim_base_name(name) if name else ""
        if policy.get("kind") == "absent":
            targets = [policy["parameter"]] if policy.get("parameter") else optional
        elif base in ("is_absent_safe", "is_input_safe", "absent"):
            inside = name[len(base) + 1:-1] if name.endswith("]") else ""
            targets = [inside] if inside in optional else optional
        else:
            continue
        for p in targets:
            if p in optional:
                bump(f"absence:{p}", strength)


def _reductions(verified_claims, pure: bool, profile: "_Profile | None" = None) -> dict:
    """The fraction each reducer group has been established to, from the
    verified claims plus the structural (examine-route) baselines."""
    C = _BITS
    base_purity = C["base_pure"] if pure else C["base_impure"]
    r: dict = {
        "identity": 0.0, "extent": 0.0, "shape": 0.0, "domain": 0.0,
        "raises": 0.0,
        "safety:is_state_safe": base_purity,
        "safety:is_deterministic": base_purity,
        "safety:is_numerically_stable": C["base_safety"],
        "safety:is_representation_safe": C["base_safety"],
        "safety:is_missing_safe": C["base_safety"],
        "safety:is_arbitrary_input_safe": C["base_arbitrary_input"],
    }

    def bump(key, val):
        val = _unit(val)
        if val > r.get(key, 0.0):
            r[key] = val

    from .records import classify_verdict
    domains = profile.domains if profile is not None else ()
    soft = [f"domain_soft:{d.name}" for d in domains]
    finite_soft = [f"domain_soft:{d.name}" for d in domains if d.finite]
    for key in soft:
        r[key] = C["base_domain_soft"]
    for d in domains:
        r[f"stated:{d.name}"] = 1.0
    # (source, strength, bindings) of each credit a claim makes to a
    # source it speaks about only over the inputs it ranges over
    scoped: list = []
    for claim in verified_claims:
        name = claim.get("name") or ""
        statement = claim.get("statement") or claim.get("law") or ""
        if not statement or statement == name:       # a freshness pseudo-claim
            continue
        # an uncorroborated disproof is already downgraded to `unknown`
        # (which scores 0 below), so a `falsified` row is always witnessed
        # knowledge; this guards that invariant if it is ever violated
        if (claim.get("meta") or {}).get("mathema.corroboration") == \
                "uncorroborated":
            continue
        verdict = claim.get("verdict") or ""
        route = claim.get("route") or ""
        st = _strength(verdict, route, claim.get("n"))
        meta = claim.get("meta") or {}
        if meta.get("mathema.companion_of"):
            # a float companion executes its parent's relation against the
            # code in float64 across the domain. Holding, it
            # establishes its family (is_numerically_stable) for the
            # function; falsified, it is a defect in the parent's
            # computation and says nothing about the family as a whole
            family = _SAFETY_SOURCE.get(meta.get("mathema.family") or "")
            if family and classify_verdict(verdict) in ("holds", "proven"):
                bump("safety:" + family, st)
            continue
        if st <= 0:
            continue
        from .families import claim_base_name, current_family_name
        base = current_family_name(claim_base_name(name))
        if base in _NO_SOURCE or _is_absence_row(claim):
            continue
        if ((claim.get("meta") or {}).get("mathema.policy") or {}).get(
                "kind") == "missing":
            # a missing-value policy row says what the function does
            # with a missing value, and nothing else
            bump("safety:is_missing_safe", st)
            continue
        if base in _SAFETY_SOURCE:
            bump("safety:" + _SAFETY_SOURCE[base], st)
            continue
        kind = _claim_kind(name, statement)
        bindings = _claim_bindings(statement) if domains else {}
        # a falsified claim is knowledge about its own source only: a
        # map shown wrong at a witness says nothing about the output's
        # envelope, its shape or what the function accepts
        holding = classify_verdict(verdict) != "falsified"
        credits: list = []
        if kind in _IDENTITY_KINDS:
            # knowing the exact map settles the output envelope, the
            # relational shape and what each parameter accepts too
            credits = ["identity"] + (["extent", "shape", *soft]
                                      if holding else [])
        elif kind == "bound":
            credits = ["extent"]
        elif kind in ("partiality", "definedness"):
            if kind == "partiality":
                bump("raises", st)
            bump("domain", st)                       # a raising guard IS a boundary
            credits = soft if holding else []
        else:                                        # the shape / relation group
            credits = ["shape"]
        if (route or "").startswith("derive:brute_force") \
                and classify_verdict(verdict) == "proven":
            # a proof visiting every point of the function's own finite
            # domain settles what that parameter accepts
            credits = credits + finite_soft
        scoped.extend((source, st, bindings) for source in credits)
    by_source: dict = {}
    for source, st, bindings in scoped:
        by_source.setdefault(source, []).append((st, bindings))
    for source, items in by_source.items():
        bump(source, _scoped_credit(items, domains) if domains
             else max(st for st, _b in items))
    if profile is not None:
        _absence_reductions(verified_claims, profile, bump)
    return r


def clarity_bits(fn=None, verified_claims=None, root: str = ".",
                 facts=None, store: "dict | None" = None,
                 library_keys: "frozenset | None" = None
                 ) -> "tuple[float, float] | None":
    """Intent:
        The entropy behind `clarity_score`: `(h0, h_remaining)`, the
        a-priori bits of the function's sources and the bits its
        verified claims, and its callees' recorded evidence, leave. None
        when the source is unavailable.
    """
    if store is None:
        from .spec import load_verified
        store = load_verified(root)
    if verified_claims is None:
        key = (f"{getattr(fn, '__module__', '')}."
               f"{getattr(fn, '__qualname__', '')}")
        verified_claims = (((store.get(key) or {}).get("entry") or {})
                           .get("claims") or []) if fn is not None else []
    rows = _clarity_rows(fn, verified_claims, root, facts, store,
                         library_keys)
    if rows is None:
        return None
    h0 = h_rem = 0.0
    for _dim, bits, left in rows:
        h0 += bits
        h_rem += left
    return h0, min(h0, max(0.0, h_rem))


def _clarity_rows(fn, verified_claims, root: str, facts,
                  store: dict, library_keys: "frozenset | None"
                  ) -> "list[tuple[str, float, float]] | None":
    """Intent:
        Each entropy source of `fn` (`_clarity_sources`) as `(dimension,
        bits, bits left)`: its a-priori bits, and the share of them its
        reducer leaves after the verified claims (`_reductions`) and the
        callees' recorded evidence. None when the source is unavailable.
    """
    profile = _clarity_profile(fn, facts, root, store, library_keys)
    if profile is None:
        return None
    reductions = _reductions(verified_claims, profile.pure, profile)
    reductions.update({f"callee:{key}": evidence
                       for key, evidence in profile.callees})
    rows = []
    for dim, bits, reducer in _clarity_sources(profile):
        bits = max(0.0, bits)
        rows.append((dim, bits,
                     bits * (1.0 - _unit(reductions.get(reducer, 0.0)))))
    return rows


def _unit(value: float) -> float:
    """`value` clamped to [0, 1]."""
    return min(1.0, max(0.0, float(value)))


def clarity_score(fn=None, verified_claims=None, root: str = ".",
                        facts=None, store: "dict | None" = None,
                        library_keys: "frozenset | None" = None
                        ) -> int | None:
    """Intent:
        The clarity score for one function, 0-100: the
        fraction of what is KNOWABLE about its behaviour that its VERIFIED
        claims pin down. It is an entropy measure, `1 - H_remaining / H0`,
        over five dimensions (what it computes, what it accepts, its
        bounds and shape, how safely it runs, where it can go wrong); each
        verified claim eliminates a share of one dimension's a-priori
        uncertainty, scaled by the mechanism that reached it. None when
        the source is unavailable (nothing to characterise); 0 when the
        source is readable but nothing is known.
    Notes:
        A dimension that CANNOT apply (a total function with no failure
        modes) carries zero entropy and drops out of the denominator, it
        is not free score. Each function it calls (a project function or
        a library function) is a hazard that only the callee's own
        recorded definedness evidence reduces, read one level down and
        never further: a callee with no such evidence keeps the whole
        charge, so it caps clarity below 100.
        A witnessed falsification of a LIVE claim counts as knowledge;
        a claim retired into the record's discoveries is history, and
        the score follows whatever replaced it. Structural facts the code shows
        (visible purity, an unguarded signature) count as examine-route
        evidence. Reads the COMMITTED verified store (`store`, loaded
        from `root` when None), no re-adjudication.
        The algorithm is versioned: `CLARITY_ALGO`.
    """
    bits = clarity_bits(fn, verified_claims, root, facts, store,
                        library_keys)
    if bits is None:
        return None
    h0, h_rem = bits
    if h0 <= 0:
        return 0
    return _entropy_score(h0, h_rem)


def _entropy_score(h0: float, h_rem: float) -> int:
    """Intent:
        `1 - h_rem / h0` as a whole percent, 0 to 100, for `h0` above 0.
        100 means every source is settled by proof: anything left,
        however small, reads 99 at most.
    """
    score = min(100, max(0, round(100 * (1.0 - h_rem / h0))))
    return 99 if score == 100 and h_rem > 0 else score


#: The five clarity aspects in order: `(id, dimension in
#: `_clarity_sources`, label)`.
_ASPECTS = (
    ("computes", "identity", "what it computes"),
    ("accepts", "domain", "what it accepts"),
    ("shape", "form", "bounds and shape"),
    ("safety", "safety", "how safely it runs"),
    ("failure", "failure", "where it can go wrong"),
)


@dataclass(frozen=True)
class Aspect:
    """One clarity aspect. `bits` are the a-priori bits of its sources and
    `left` the bits its verified claims, and its callees' recorded
    evidence, leave. An aspect with no bits cannot apply: `applies` is
    False, `score` None and `weight` 0. Otherwise `score` is `1 - left /
    bits` as a whole percent (99 at most while anything is left) and
    `weight` is its share of all the bits, so the weights of the aspects
    that apply sum to 1."""
    id: str
    label: str
    bits: float
    left: float
    applies: bool
    score: int | None
    weight: float


@dataclass(frozen=True)
class ClarityAspects:
    """A function's clarity by aspect: the five `aspects` in `_ASPECTS`
    order, the function's a-priori bits `h0` and bits `left`, its
    `clarity_score`, and the clarity algorithm version `algo`. `score`
    is the `weight`-weighted mean of the aspects' unrounded scores,
    rounded."""
    aspects: tuple[Aspect, ...]
    h0: float
    left: float
    score: int | None
    algo: str


def _aspects_of(bits_left: dict) -> tuple[Aspect, ...]:
    """The five `Aspect`s from `{dimension: (bits, left)}`, each weighted
    by its share of the total bits."""
    total = sum(b for b, _l in bits_left.values())
    out = []
    for ident, dim, label in _ASPECTS:
        bits, left = bits_left.get(dim, (0.0, 0.0))
        applies = bits > 0
        out.append(Aspect(ident, label, bits, left, applies,
                          _entropy_score(bits, left) if applies else None,
                          bits / total if applies else 0.0))
    return tuple(out)


def clarity_aspects(fn=None, verified_claims=None, root: str = ".",
                    facts=None, store: "dict | None" = None,
                    library_keys: "frozenset | None" = None
                    ) -> ClarityAspects | None:
    """Intent:
        `clarity_score` for one function split into its five aspects:
        each aspect gathers the entropy sources of one dimension
        (`_clarity_sources`), with their a-priori bits and the bits the
        verified claims leave, read exactly as `clarity_bits` reads them.
        None when the source is unavailable.
    Notes:
        The function's score is the mean of its aspect scores weighted by
        each aspect's share of the a-priori bits, `1 - left / h0`, so an
        aspect that cannot apply (no sources, no bits) has weight 0 and
        no score, and adds nothing to the score.
    """
    if store is None:
        from .spec import load_verified
        store = load_verified(root)
    if verified_claims is None:
        key = (f"{getattr(fn, '__module__', '')}."
               f"{getattr(fn, '__qualname__', '')}")
        verified_claims = (((store.get(key) or {}).get("entry") or {})
                           .get("claims") or []) if fn is not None else []
    rows = _clarity_rows(fn, verified_claims, root, facts, store,
                         library_keys)
    if rows is None:
        return None
    per: dict = {}
    for dim, bits, left in rows:
        b, rem = per.get(dim, (0.0, 0.0))
        per[dim] = (b + bits, rem + left)
    h0 = sum(b for b, _l in per.values())
    left = min(h0, max(0.0, sum(rem for _b, rem in per.values())))
    return ClarityAspects(_aspects_of(per), h0, left,
                          _entropy_score(h0, left) if h0 > 0 else 0,
                          CLARITY_ALGO)


def _pool_aspects(weighted) -> dict[str, Aspect]:
    """Intent:
        The five aspects rolled up over `[(w, ClarityAspects), ...]` by
        pooled bits: each aspect's `bits` and `left` are `sum(w * bits)`
        and `sum(w * left)` over the functions where it applies, its
        score `1 - left / bits`, and its weight its share of the pooled
        bits of all five.
    """
    per: dict = {}
    for w, ca in weighted:
        for (_ident, dim, _label), a in zip(_ASPECTS, ca.aspects):
            if a.applies:
                b, rem = per.get(dim, (0.0, 0.0))
                per[dim] = (b + w * a.bits, rem + w * a.left)
    return {a.id: a for a in _aspects_of(per)}


def repo_clarity_aspects(root: str = ".", targets=None) -> dict[str, Aspect]:
    """Intent:
        The five clarity aspects rolled up across the population
        `repo_badges` scores, by pooled bits: for each aspect, `1 -
        sum(w * left) / sum(w * bits)` with `w` each function's
        centrality weight (`centrality.centrality_weights`), over the
        functions where it applies; keyed by aspect id in `_ASPECTS`
        order. A function whose source is unavailable drops out.
    Notes:
        Repo clarity is still a centrality-weighted mean of function
        scores, so the five do not yet roll up exactly into it; it
        becomes pooled bits by `POOLED_REPO_CLARITY_BY`.
    """
    from ._run_scope import run_scope
    from .centrality import centrality_weights
    from .compendium import load_library_claims
    from .spec import load_verified
    root = os.path.abspath(root)
    with run_scope():
        functions = _population(targets, root)
        weights = centrality_weights(functions)
        store = load_verified(root)
        library_keys = frozenset(load_library_claims(root))
        weighted = []
        for key, fn in functions.items():
            claims = ((store.get(key) or {}).get("entry", {})
                      .get("claims") or [])
            ca = clarity_aspects(fn, claims, root, store=store,
                                 library_keys=library_keys)
            if ca is not None:
                weighted.append((weights.get(key, 1.0), ca))
    return _pool_aspects(weighted)


@dataclass(frozen=True)
class BadgeScores:
    """The four repo numbers plus the per-function rows behind them.
    `implementation`/`intent`/`clarity` are 0-100; `overall` is the
    area of the triangle the three span on spokes 120 degrees apart
    (`triangle_area`, 0-100), the single health number CI diffs across
    commits. `per_function` maps each key to its own three scores (a
    clarity None means the function posed no question). `capped` maps
    each key whose step outran the wall-clock cap to the scores that
    step feeds (`implementation`, `intent`, `clarity`); see
    `repo_badges`."""
    implementation: int | None
    intent: int
    clarity: int
    overall: int | None
    per_function: dict = field(default_factory=dict)
    algo: str = CLARITY_ALGO
    capped: dict = field(default_factory=dict)


def _population(targets, root: str) -> dict:
    """Intent:
        The `{key: fn}` population the badges score over: every function
        defined under `targets`, or, rootwide (no targets), every
        function the declared/verified store knows. One population feeds
        all three scores and the centrality graph, so they line up.
        The targets and keys are imported with `root` on `sys.path`, so a
        worker process finds the same population as the parent.
    """
    from .targets import _root_on_path
    if targets:
        from .audit import discover
        with _root_on_path(root):
            return dict(discover(list(targets)))
    from .conjecture import _resolve_func_ref
    from .spec import load_declared, load_verified
    keys = sorted(set(load_declared(root)) | set(load_verified(root)))
    out = {}
    with _root_on_path(root):
        for key in keys:
            fn = _resolve_func_ref(key)
            if fn is not None:
                out[key] = fn
    return out


def _weighted_mean(pairs: list[tuple[float, float]]) -> int:
    """A centrality-weighted mean of `(weight, score)` pairs, rounded;
    pairs with a None score are dropped by the caller. 0 when empty."""
    total_w = sum(w for w, _ in pairs)
    if total_w <= 0:
        return 0
    return round(sum(w * s for w, s in pairs) / total_w)


def triangle_area(a: float, b: float, c: float) -> int:
    """Intent:
        The overall/health number, 0-100, for implementation a, intent b
        and clarity c: the share of the full frame shaded by the triangle
        whose three spokes, of lengths a, b and c, sit 120 degrees apart.
        Two spokes x and y at angle t enclose a wedge of area
        `x * y * sin(t) / 2`, so with equal angles each pair counts the
        same and the share is `(a*b + b*c + c*a) / 3` on the 0-1
        fractions. It is 100 when all three are 100, s squared when all
        three are s, and a single zero leaves the one remaining wedge:
        `(100, 100, 0)` reads 33.
    """
    fa, fb, fc = a / 100.0, b / 100.0, c / 100.0
    return round(100 * (fa * fb + fb * fc + fc * fa) / 3.0)


class _Capped(Exception):
    """A per-function step that outran its wall-clock cap."""


def _capped(step):
    """Intent:
        `step()` under the badges step cap
        (`_timeout.BADGES_STEP_TIMEOUT_SECONDS`).

    Raises:
        _Capped: the cap fired before `step` returned.
    """
    from . import _timeout
    try:
        return _timeout._with_timeout(
            step, _timeout.BADGES_STEP_TIMEOUT_SECONDS)
    except TimeoutError:
        raise _Capped() from None


@contextlib.contextmanager
def _state_warnings_once():
    """Intent:
        Within the block, show each distinct `StateDependenceWarning`
        (one per function, its text names the function and the state it
        reads) once, however many times the run analyses that function;
        every other warning is shown as it would be outside.
    """
    import warnings

    from .analysis import StateDependenceWarning
    seen: set = set()
    with warnings.catch_warnings():
        show = warnings.showwarning

        def _show(message, category, filename, lineno, file=None,
                  line=None):
            if issubclass(category, StateDependenceWarning):
                text = str(message)
                if text in seen:
                    return
                seen.add(text)
            show(message, category, filename, lineno, file, line)

        warnings.showwarning = _show
        yield


def default_jobs() -> int:
    """Intent:
        The number of worker processes a badges run uses unless told
        otherwise: the machine's CPU count, at most 4.
    """
    import os
    return max(1, min(os.cpu_count() or 1, 4))


def repo_badges(targets=None, root: str = ".",
                implementation: bool = True,
                progress=None, jobs: int = 1,
                cache: "bool | str" = True) -> BadgeScores:
    """Intent:
        Compute the badges over the population. Implementation is the raw
        repo line ratio of the test-union-probe-union-derive coverage (no
        averaging, no centrality); intent and clarity are
        centrality-weighted means of their per-function scores. `overall`
        is `triangle_area` of the three. `implementation=False` SKIPS the coverage
        pass entirely: the implementation score and `overall` come back
        None (nothing is output for them), it does not fall back to a
        cheaper, different number. `progress`, when given, is called as
        `progress(done, total)` after each function is scored. `jobs`
        above 1 scores the functions in that many worker processes.
        `cache` True reads and writes the per-function cache
        (`_badges_cache`), `"refresh"` computes every function again and
        writes the cache, and False neither reads nor writes it.
    Notes:
        Implementation is the real union of all three sources, so it
        re-runs `check()` (under line tracing) for a function whose lines
        the tests do not already fully cover; a function a FRESH report
        fully covers is short-circuited (its union already equals its
        statement set, so the traced pass is provably redundant and
        skipped), keeping the identical number at lower cost. A stale
        report's lines never count (`inventory.coverage_freshness`).
        Clarity reads the
        committed verified store (no re-adjudication) and is recorded with
        its algorithm version in `algo` (`CLARITY_ALGO`). A clarity
        None (source unavailable) drops out of the clarity roll-up.
        The run shares its reads (`_run_scope.run_scope`): the stores,
        the claims files and the library claims are read once, in each
        worker process too. Each function's three steps run under the
        badges step cap (`_timeout.BADGES_STEP_TIMEOUT_SECONDS`), which
        is a main-thread alarm, so it holds in every worker process; a
        step the cap stops is named in `capped`, its function's
        implementation counts the fresh test lines alone, and its intent
        or clarity is None and drops out of that roll-up. A function's
        result is the same whichever process scores it, and is rolled up
        in population order, so the scores do not depend on `jobs`. A
        cached result is used only when its digest matches exactly
        (`_badges_cache.function_digest`: the function, everything it
        statically reaches, their records and the environment; a
        function reached only at run time is not part of it, which
        `"refresh"` covers), and a result is never cached
        when any wall-clock cap fired while scoring it (a capped step,
        or a cap inside its check), since that result depends on the
        machine's load. A `StateDependenceWarning` is shown once
        per function, a cached function's included.
    """
    from ._run_scope import run_scope
    with run_scope(), _state_warnings_once():
        return _repo_badges(targets, root, implementation, progress,
                            max(1, int(jobs or 1)), cache)


def _score_context(root: str, implementation: bool) -> dict:
    """Intent:
        What every function's scoring reads, loaded once: the declared
        and verified stores, the library keys, the test report and its
        freshness, and the docsync cache of callees already measured.
    """
    from .compendium import load_library_claims
    from .inventory import coverage_freshness, read_test_coverage
    from .spec import load_declared, load_verified
    return {"root": root, "implementation": implementation,
            "verified": load_verified(root), "declared": load_declared(root),
            "library_keys": frozenset(load_library_claims(root)),
            "coverage_data": (read_test_coverage(root) if implementation
                              else None),
            "freshness": coverage_freshness(root) if implementation else None,
            "sync_cache": {}}


def _test_reading(fn, ctx: dict) -> "tuple[set, set, bool]":
    """Intent:
        `(statements, test_lines, fresh)` for `fn`: its statement lines,
        the ones the test report executed, and whether the report is
        fresh for its file.
    """
    from .impl_coverage import _external_lines, _line_range, _statement_lines
    stmts = _statement_lines(fn)
    test_cov = _external_lines(fn, ctx["coverage_data"]) & stmts
    rng = _line_range(fn)
    fresh = rng is not None and not ctx["freshness"].is_stale(rng[0])
    return stmts, test_cov, fresh


def _warning_rows(caught, root: str = ".") -> list:
    """Intent:
        Recorded warnings as plain rows, `[category module, category
        name, text, filename, line]`, a file under `root` named relative
        to it and any other by its base name, so a row carries no
        absolute local path.
    """
    return [[w.category.__module__, w.category.__qualname__,
             str(w.message), _relative_name(str(w.filename), root),
             int(w.lineno or 0)]
            for w in caught]


def _relative_name(filename: str, root: str) -> str:
    """Intent:
        `filename` relative to `root` (with `/` separators) when it lies
        under it, else its base name.
    """
    base = os.path.realpath(root)
    path = os.path.realpath(filename) if os.path.isabs(filename) else filename
    if os.path.isabs(path):
        try:
            inside = os.path.commonpath([path, base]) == base
        except ValueError:
            inside = False
        return (os.path.relpath(path, base) if inside
                else os.path.basename(path)).replace(os.sep, "/")
    return filename.replace(os.sep, "/")


def _reissue(rows, shown: set) -> None:
    """Intent:
        Show each warning row (`_warning_rows`) not already in `shown`,
        as the warning it was.
    """
    import importlib
    import warnings
    for row in rows:
        marker = tuple(row)
        if marker in shown:
            continue
        shown.add(marker)
        module, name, text, filename, line = row
        try:
            category = getattr(importlib.import_module(module), name)
            if not (isinstance(category, type)
                    and issubclass(category, Warning)):
                category = UserWarning
        except Exception:
            category = UserWarning
        warnings.warn_explicit(text, category, filename, line)


def _source_facts(fn):
    """Intent:
        `fn`'s facts as read statically off its source
        (`analysis.effective_facts`), the warnings that reading raises
        left to show (a `StateDependenceWarning` for a function that
        reads a module global or a name with no binding); None when
        they cannot be read. Nothing in `fn` is called.
    """
    from .analysis import effective_facts
    try:
        return effective_facts(fn)
    except Exception:
        return None


def _score_one(key: str, fn, ctx: dict) -> dict:
    """Intent:
        One function's contribution to the badges: `statements` and
        `covered` line counts (None without the coverage pass),
        `intent`, `clarity`, the steps the cap stopped (`capped`), the
        warnings shown while scoring it (`warnings`, those raised by
        reading its source statically included), and `timed_out`,
        whether any wall-clock cap fired while scoring it (a proof cap
        in its check, recorded as `mathema.timeout`, included), which
        makes the result depend on the machine's load.
    """
    import warnings

    from . import _timeout
    from .docstring import docstring_sync
    from .impl_coverage import function_coverage
    root = ctx["root"]
    stopped: list = []
    out: dict = {"key": key, "statements": None, "covered": None}
    fired = _timeout._WallClockExpired.fired
    recorded_timeout = False
    with warnings.catch_warnings(record=True) as caught:
        if ctx["implementation"]:
            stmts, test_cov, fresh = _test_reading(fn, ctx)
            if stmts and fresh and not (stmts - test_cov):
                covered, statements = stmts, stmts   # fresh tests cover it all
            else:
                try:
                    fc = _capped(lambda: function_coverage(
                        fn, root=root, coverage_data=ctx["coverage_data"],
                        freshness=ctx["freshness"],
                        declared_store=ctx["declared"],
                        verified_store=ctx["verified"]))
                    covered = fc.covered & fc.statements
                    statements = fc.statements
                    recorded_timeout = fc.timed_out
                except _Capped:
                    stopped.append("implementation")
                    statements = stmts
                    covered = test_cov if fresh else set()
            out["statements"] = len(statements)
            out["covered"] = len(covered)
        try:
            out["intent"] = _capped(lambda: docstring_sync(
                fn, root=root, declared=ctx["declared"],
                verified=ctx["verified"], claims_floor=0,
                sync_cache=ctx["sync_cache"]).percent)
        except _Capped:
            stopped.append("intent")
            out["intent"] = None
        claims = ((ctx["verified"].get(key) or {}).get("entry", {})
                  .get("claims") or [])
        try:
            out["clarity"] = _capped(lambda: clarity_score(
                fn, verified_claims=claims, root=root,
                facts=_source_facts(fn),
                store=ctx["verified"], library_keys=ctx["library_keys"]))
        except _Capped:
            stopped.append("clarity")
            out["clarity"] = None
    out["capped"] = stopped
    out["warnings"] = _warning_rows(caught, root)
    out["timed_out"] = bool(stopped or recorded_timeout
                            or _timeout._WallClockExpired.fired != fired)
    return out


#: a worker process's population and scoring context
_WORKER: dict = {}


def _worker_start(path: list, targets, root: str,
                  implementation: bool) -> None:
    """Intent:
        Set up a worker process: the parent's import path, a run scope
        held for the life of the process, the population and the
        scoring context.
    """
    import sys

    from ._run_scope import run_scope
    sys.path[:] = path
    stack = contextlib.ExitStack()
    stack.enter_context(run_scope())
    _WORKER.update(stack=stack, functions=_population(targets, root),
                   ctx=_score_context(root, implementation))


def _worker_score(key: str) -> "tuple[str, dict | None]":
    """Intent:
        `(key, result)` for the function `key` in a worker process, the
        result None when the worker's population does not hold it.
    """
    fn = _WORKER["functions"].get(key)
    if fn is None:
        return key, None
    return key, _score_one(key, fn, _WORKER["ctx"])


def _score_in_workers(keys: list, jobs: int, targets, root: str,
                      implementation: bool, done) -> list:
    """Intent:
        Score `keys` across `jobs` worker processes, calling
        `done(key, result)` for each as it arrives; returns the keys no
        worker scored.
    """
    import multiprocessing
    import sys
    from concurrent.futures import ProcessPoolExecutor, as_completed
    left = set(keys)
    try:
        pool = ProcessPoolExecutor(
            max_workers=min(jobs, len(keys)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_start,
            initargs=(list(sys.path), list(targets) if targets else None,
                      root, implementation))
    except Exception:
        return keys
    try:
        futures = [pool.submit(_worker_score, key) for key in keys]
        for future in as_completed(futures):
            try:
                key, result = future.result()
            except Exception:
                continue
            if result is not None:
                left.discard(key)
                done(key, result)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return [key for key in keys if key in left]


def _repo_badges(targets, root: str, implementation: bool,
                  progress, jobs: int, cache) -> BadgeScores:
    """Intent:
        `repo_badges` inside its run scope.
    """
    import os

    from . import _badges_cache
    from .centrality import centrality_weights

    root = os.path.abspath(root)
    functions = _population(targets, root)
    ctx = _score_context(root, implementation)
    reading = bool(cache) and cache != "refresh"
    digests: dict = {}
    if cache:
        env = _badges_cache.environment_digest(root, ctx["library_keys"])
        reach = _badges_cache.Reach(root, ctx["verified"], ctx["declared"])
        reaches = {key: reach.digest(env, key, fn)
                   for key, fn in functions.items()}
        for key, fn in functions.items():
            fresh, test_lines = False, ()
            if implementation:
                _stmts, test_lines, fresh = _test_reading(fn, ctx)
            digests[key] = _badges_cache.function_digest(
                reaches[key], implementation, fresh, test_lines)
        weights_key = _badges_cache.weights_digest(env, reaches)
    weights = None
    if reading:
        kept = _badges_cache.read(root, weights_key)
        weights = (kept or {}).get("weights")
    if weights is None:
        weights = centrality_weights(functions)
        if cache:
            _badges_cache.write(root, weights_key, {"weights": weights})

    results: dict = {}
    shown: set = set()
    total = len(functions)

    def finished(key: str, result: dict, computed: bool) -> None:
        results[key] = result
        _reissue(result.get("warnings") or [], shown)
        if computed and cache and not result["capped"] \
                and not result.get("timed_out"):
            _badges_cache.write(root, digests[key], result)
        if progress is not None:
            progress(len(results), total)

    todo = []
    for key in functions:
        hit = _badges_cache.read(root, digests[key]) if reading else None
        if hit is not None:
            finished(key, hit, computed=False)
        else:
            todo.append(key)
    if jobs > 1 and len(todo) > 1:
        todo = _score_in_workers(
            todo, jobs, targets, root, implementation,
            lambda key, result: finished(key, result, computed=True))
    for key in todo:
        finished(key, _score_one(key, functions[key], ctx), computed=True)

    covered_lines = statement_lines = 0
    intent_pairs: list[tuple[float, float]] = []
    behav_pairs: list[tuple[float, float]] = []
    per_function: dict = {}
    capped: dict = {}
    for key in functions:
        result = results[key]
        w = weights.get(key, 1.0)
        impl = None
        if implementation:
            covered, statements = result["covered"], result["statements"]
            covered_lines += covered
            statement_lines += statements
            # a function with no statement line to read (no source) has
            # unknown coverage: no score, and no lines in the ratio
            impl = round(100 * covered / statements) if statements else None
        if result["intent"] is not None:
            intent_pairs.append((w, result["intent"]))
        if result["clarity"] is not None:
            behav_pairs.append((w, result["clarity"]))
        per_function[key] = {"implementation": impl,
                             "intent": result["intent"],
                             "clarity": result["clarity"]}
        if result["capped"]:
            capped[key] = tuple(result["capped"])

    intent = _weighted_mean(intent_pairs)
    clarity = _weighted_mean(behav_pairs)
    if implementation:
        impl_score = (round(100 * covered_lines / statement_lines)
                      if statement_lines else None)
        overall = (triangle_area(impl_score, intent, clarity)
                   if impl_score is not None else None)
    else:
        impl_score = overall = None
    return BadgeScores(implementation=impl_score, intent=intent,
                       clarity=clarity, overall=overall,
                       per_function=per_function, capped=capped)


# --- the radar triangle -----------------------------------------------
# Three spokes from a common centre, 120 degrees apart: CLARITY straight
# up (90 degrees), IMPL down-left (210) and INTENT down-right (330),
# angles counter-clockwise from the positive x axis. The frame joins the
# three spokes' tips; each score is the point at its fraction of its
# spoke, and the triangle those points span is the current state. Two
# spokes of lengths x and y at 120 degrees enclose a wedge of
# x * y * sin(120) / 2, so the score triangle's share of the frame is
# (ab + bc + ca) / 3, which is `triangle_area`; the SVG fills it exactly
# and the ASCII draws its outline. The ASCII grid is a fixed integer canvas, so the same
# scores always render the same bytes (clean git diffs). A terminal cell
# is about twice as tall as it is wide, so columns are scaled by sqrt(3),
# about 1.73 to 1, which puts each slanted edge at one column per row.
_ORDER = ("CLARITY", "IMPL", "INTENT")
_SPOKE_DEG = {"CLARITY": 90.0, "IMPL": 210.0, "INTENT": 330.0}
_DOT, _CORNER, _CENTRE, _MARK, _EDGE = "·", "◆", "+", "●", "•"
_ASCII_RADIUS = 10                    # rows from the centre to a tip
_ASCII_XSCALE = 3 ** 0.5              # columns per row of height
_ASCII_CENTRE = (15, 10)              # (column, row)


#: A score below this counts as empty for drawing the triangle.
TRIANGLE_HIDE_BELOW = 5
#: The triangle is not drawn when at least this many scores are empty
#: (or unknown): two empty scores leave only a line or a point, while a
#: single one still leaves the wedge between the other two.
TRIANGLE_HIDE_WHEN_COUNT = 2


def _triangle_hidden(a, b, c) -> bool:
    """Whether the triangle for scores a, b, c is too degenerate to draw:
    at least `TRIANGLE_HIDE_WHEN_COUNT` of them unknown (None) or below
    `TRIANGLE_HIDE_BELOW`."""
    empty = sum(1 for v in (a, b, c) if v is None or v < TRIANGLE_HIDE_BELOW)
    return empty >= TRIANGLE_HIDE_WHEN_COUNT


def _spoke_xy(name: str, fraction: float, centre, radius: float,
              xscale: float = 1.0) -> tuple:
    """The point at `fraction` (0 to 1) of spoke `name`, from `centre`
    with tip at `radius`, on a canvas whose y grows downwards and whose
    x is stretched by `xscale`."""
    import math
    t = math.radians(_SPOKE_DEG[name])
    return (centre[0] + xscale * radius * fraction * math.cos(t),
            centre[1] - radius * fraction * math.sin(t))


def _line_cells(x0: int, y0: int, x1: int, y1: int) -> list:
    """The grid cells of the segment between two cells: one cell per step
    along the longer axis, the other coordinate the nearest to the true
    line, a half rounded up."""
    dx, dy = x1 - x0, y1 - y0
    n = max(abs(dx), abs(dy))
    if n == 0:
        return [(x0, y0)]

    def near(d, k):
        return (2 * d * k + n) // (2 * n)

    return [(x0 + near(dx, k), y0 + near(dy, k)) for k in range(n + 1)]


def render_triangle(a: int, b: int, c: int) -> str:
    """Intent:
        The radar for scores (implementation a, intent b, clarity c), each
        0-100, on three spokes 120 degrees apart from a common centre
        (`+`): CLARITY up, IMPL down-left, INTENT down-right. The dotted
        outer triangle with its `◆` tips is the full 100/100/100 frame;
        each score is a `●` at its fraction of its spoke, and the triangle
        those three points span is outlined in `•`, edges that run along
        the frame keeping its dots. The outline shows the shape; its
        share of the frame, the overall number (`triangle_area`), is
        drawn exactly by `render_svg`. The scores label the frame from
        outside, with CLARITY above, IMPL and INTENT below and the
        overall under them.
        When `_triangle_hidden` (two or more scores under 5) the shape is
        degenerate and is not drawn, only the numbers are shown; so too
        when a score is unknown (None), shown as `unknown`.
    """
    if None in (a, b, c):
        def said(v):
            return "unknown" if v is None else v
        return (f"IMPL {said(a)}   INTENT {said(b)}   CLARITY {said(c)}   "
                f"overall unknown\n(no triangle: a dimension is unknown)")
    overall = triangle_area(a, b, c)
    scores = {"IMPL": a, "INTENT": b, "CLARITY": c}
    if _triangle_hidden(a, b, c):
        return (f"IMPL {a}   INTENT {b}   CLARITY {c}   overall {overall}\n"
                f"(no triangle: {TRIANGLE_HIDE_WHEN_COUNT} or more dimensions "
                f"are below {TRIANGLE_HIDE_BELOW}%)")
    r, xs, centre = _ASCII_RADIUS, _ASCII_XSCALE, _ASCII_CENTRE
    tips = {n: _spoke_xy(n, 1.0, centre, r, xs) for n in _ORDER}
    w = round(tips["INTENT"][0]) + 1
    h = round(tips["IMPL"][1]) + 1
    grid = [[" "] * w for _ in range(h)]

    def put(x, y, ch, over=False):
        if 0 <= y < h and 0 <= x < w and (over or grid[y][x] == " "):
            grid[y][x] = ch

    top, left, right = tips["CLARITY"], tips["IMPL"], tips["INTENT"]
    for y in range(h):                              # the two slanted edges
        k = (y - top[1]) / (left[1] - top[1])
        put(round(top[0] + k * (left[0] - top[0])), y, _DOT)
        put(round(top[0] + k * (right[0] - top[0])), y, _DOT)
    for x in range(round(left[0]), round(right[0]) + 1):   # the base
        put(x, round(left[1]), _DOT)
    for x, y in tips.values():
        put(round(x), round(y), _CORNER, over=True)
    put(centre[0], centre[1], _CENTRE, over=True)
    inner = {}
    for n in _ORDER:
        x, y = _spoke_xy(n, max(0.0, min(1.0, scores[n] / 100.0)),
                         centre, r, xs)
        inner[n] = (round(x), round(y))
    for i, n in enumerate(_ORDER):                  # the score outline
        for x, y in _line_cells(*inner[n], *inner[_ORDER[i - 1]]):
            put(x, y, _EDGE)
    for name in _ORDER:                             # the score points on top
        put(*inner[name], _MARK, over=True)
    body = "\n".join("".join(row).rstrip() for row in grid)

    def centred(text):
        return " " * max(0, centre[0] - len(text) // 2) + text

    impl, intent = f"IMPL {a}", f"INTENT {b}"
    gap = max(3, w - len(impl) - len(intent))
    return (f"{centred(f'CLARITY {c}')}\n{body}\n"
            f"{impl}{' ' * gap}{intent}\n"
            f"{centred(f'overall {overall}')}")


# --- emission ---------------------------------------------------------
# The Tetrion Labs identity (brand tokens v1): warm ink and paper
# neutrals with a single green accent. The accent is legible on the ink
# ground only; its darker companion carries white text in the shields.
_INK = "#1A1714"            # card ground
_LINE = "#33302B"           # rules and spokes on dark
_GRAPHITE = "#4A443E"       # the faint 100/100/100 frame
_DMUTE = "#8A837B"          # secondary type on dark
_PAPER = "#FAF8F5"          # primary type on dark
_ACCENT = "#3ECF8E"         # the scored triangle and its vertices
_ACCENT_STRONG = "#0E7A47"  # shields message fill, white text on it
_SVG_PALETTE = frozenset({_INK, _LINE, _GRAPHITE, _DMUTE, _PAPER, _ACCENT})
_DISPLAY_FONT = ("'Space Grotesk',-apple-system,BlinkMacSystemFont,"
                 "'Segoe UI',sans-serif")
_MONO_FONT = "'JetBrains Mono',ui-monospace,Menlo,Consolas,monospace"

_BADGE_LABEL = {"implementation": "implementation",
                "intent": "intent",
                "clarity": "clarity"}


def _value_color(pct: int) -> str:
    if pct >= 80:
        return "#2da44e"
    if pct >= 60:
        return "#bf8700"
    if pct >= 40:
        return "#d1741f"
    return "#cf222e"


def shields_payloads(scores: BadgeScores) -> dict:
    """The three shields.io endpoint payloads (`schemaVersion`/`label`/
    `message`/`color`/`labelColor`), keyed implementation/intent/clarity.
    Each renders as a badge a README references by its raw URL, in the
    Tetrion Labs colours: an ink label and a deep green message."""
    out = {}
    for dim in ("implementation", "intent", "clarity"):
        value = getattr(scores, dim)
        out[dim] = {"schemaVersion": 1, "label": _BADGE_LABEL[dim],
                    "message": "unknown" if value is None else f"{value}%",
                    "color": _ACCENT_STRONG,
                    "labelColor": _INK}
    return out


# The SVG card's geometry, in the card's own coordinates: the spokes
# (`_SPOKE_DEG`, through `_spoke_xy`) leave `_SVG_CENTRE` and their tips
# sit at `_SVG_RADIUS`, so the frame is (100, 20), (169.3, 140) and
# (30.7, 140). Rings mark 25, 50 and 75 percent of the radius. CLARITY's
# label is centred `_SVG_LABEL_ABOVE` above its tip, the other two are
# centred `_SVG_LABEL_BELOW` below theirs, and the overall number is a
# caption under the figure. The figure occupies x -30 to 230 and y -4 to
# 168; the card adds a header above and the caption below, and is drawn
# at `_SVG_SCALE` times the viewBox size.
_SVG_CENTRE = (100.0, 100.0)
_SVG_RADIUS = 80.0
_SVG_RINGS = (0.25, 0.5, 0.75)
_SVG_LABEL_ABOVE = 10.0
_SVG_LABEL_BELOW = 18.0
_SVG_VIEWBOX = (-30.0, -30.0, 260.0, 242.0)
_SVG_SCALE = 1.4
_SVG_CAPTION_Y = 196.0


def _svg_point(name: str, score) -> tuple:
    """Score `score` (0-100) on spoke `name` of the SVG card; an unknown
    score (None) sits at the centre."""
    f = 0.0 if score is None else max(0.0, min(1.0, score / 100.0))
    return _spoke_xy(name, f, _SVG_CENTRE, _SVG_RADIUS)


def _svg_points(pts) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _svg_label_xy(name: str) -> tuple:
    """Where spoke `name`'s label is centred: above the CLARITY tip,
    below the other two."""
    x, y = _spoke_xy(name, 1.0, _SVG_CENTRE, _SVG_RADIUS)
    if name == "CLARITY":
        return x, y - _SVG_LABEL_ABOVE
    return x, y + _SVG_LABEL_BELOW


def _svg_shape(scores: BadgeScores) -> str:
    """The scored triangle: its fill, stroke and round joins."""
    pts = [_svg_point("CLARITY", scores.clarity),
           _svg_point("INTENT", scores.intent),
           _svg_point("IMPL", scores.implementation)]
    return (f'<polygon class="head" points="{_svg_points(pts)}" '
            f'fill="{_ACCENT}" fill-opacity="0.16" stroke="{_ACCENT}" '
            'stroke-width="2" stroke-linejoin="round"/>')


def render_svg(scores: BadgeScores) -> str:
    """A dark-card twin of the ASCII triangle, on the same three spokes
    from a common centre, 120 degrees apart: CLARITY up, INTENT
    down-right, IMPL down-left. Rings at a quarter, a half and three
    quarters of the radius, the spokes, the full 100/100/100 frame and the
    scored triangle, its share of the frame exactly the overall number
    (`triangle_area`), which is the caption under the figure. The scored
    triangle is left out when `_triangle_hidden`. The layers
    are drawn in order, so a further shape (an earlier snapshot's) goes in
    before the scored one. Self-contained (no external CSS, fonts or
    script), so it reads the same on a light or a dark README."""
    vx, vy, vw, vh = _SVG_VIEWBOX
    cx, cy = _SVG_CENTRE
    tips = {n: _spoke_xy(n, 1.0, _SVG_CENTRE, _SVG_RADIUS)
            for n in ("CLARITY", "INTENT", "IMPL")}
    frame = [tips["CLARITY"], tips["INTENT"], tips["IMPL"]]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{vw * _SVG_SCALE:.0f}" height="{vh * _SVG_SCALE:.0f}" '
        f'viewBox="{vx:.0f} {vy:.0f} {vw:.0f} {vh:.0f}" '
        f'font-family="{_MONO_FONT}">',
        f'<rect x="{vx + 0.5:.1f}" y="{vy + 0.5:.1f}" width="{vw - 1:.0f}" '
        f'height="{vh - 1:.0f}" rx="8" fill="{_INK}" stroke="{_LINE}"/>',
        # the header: the product name in the bracket-label motif
        f'<text x="{vx + 12:.0f}" y="{vy + 18:.0f}" fill="{_DMUTE}" '
        'font-size="9" letter-spacing="1.2">[ mathema ]</text>',
    ]
    for f in _SVG_RINGS:
        ring = [(cx + f * (x - cx), cy + f * (y - cy)) for x, y in frame]
        parts.append(f'<polygon class="ring" points="{_svg_points(ring)}" '
                     f'fill="none" stroke="{_LINE}" stroke-width="1"/>')
    parts.append(f'<polygon class="frame" points="{_svg_points(frame)}" '
                 f'fill="none" stroke="{_GRAPHITE}" stroke-width="1.5"/>')
    for x, y in frame:
        parts.append(f'<line x1="{cx:.0f}" y1="{cy:.0f}" x2="{x:.1f}" '
                     f'y2="{y:.1f}" stroke="{_GRAPHITE}" stroke-width="1"/>')
    if not _triangle_hidden(scores.implementation, scores.intent,
                            scores.clarity):
        parts.append(_svg_shape(scores))
    for name, sc in (("CLARITY", scores.clarity), ("INTENT", scores.intent),
                     ("IMPL", scores.implementation)):
        lx, ly = _svg_label_xy(name)
        parts.append(f'<text class="label" x="{lx:.1f}" y="{ly:.1f}" '
                     'font-size="11" letter-spacing="1.2" '
                     'text-anchor="middle">'
                     f'<tspan fill="{_DMUTE}">{name}</tspan> '
                     f'<tspan fill="{_PAPER}" font-weight="600">'
                     f'{"unknown" if sc is None else f"{sc}%"}</tspan>'
                     '</text>')
    # the caption: the overall number, then its name
    overall = "unknown" if scores.overall is None else f"{scores.overall}%"
    parts.append(f'<text class="caption" x="{cx - 4:.0f}" '
                 f'y="{_SVG_CAPTION_Y:.0f}" fill="{_PAPER}" '
                 f'font-family="{_DISPLAY_FONT}" font-size="26" '
                 f'font-weight="600" text-anchor="end">{overall}</text>')
    parts.append(f'<text class="caption" x="{cx + 4:.0f}" '
                 f'y="{_SVG_CAPTION_Y:.0f}" fill="{_DMUTE}" font-size="11" '
                 'letter-spacing="1.2" text-anchor="start">overall</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def ci_snapshot(scores: BadgeScores) -> dict:
    """A machine-readable snapshot for CI: the four repo numbers plus the
    per-function rows, so a job can compute and comment the area delta
    between two commits. `clarity_algo` records the clarity algorithm
    version, so a diff across a version bump reads as an algorithm change,
    not a regression. `capped`, present only when a step stopped at the
    badges step cap, lists `[key, steps]` for each such function, sorted
    by key."""
    out = {"implementation": scores.implementation,
           "intent": scores.intent,
           "clarity": scores.clarity,
           "overall": scores.overall,
           "clarity_algo": scores.algo,
           "per_function": scores.per_function}
    if scores.capped:
        out["capped"] = [[key, list(steps)]
                         for key, steps in sorted(scores.capped.items())]
    return out


# The standard, documented home for the written badge artifacts, under
# the tracked `.mathema/` so a README can embed `triangle.svg` by its
# in-repo path. `mathema badges --out` writes here by default.
DEFAULT_BADGE_DIR = ".mathema/badges"

# What `mathema badges` and the MCP `badges` tool answer with while
# MATHEMA_BADGES is off.
MOVED_NOTICE = ("badges now come from `mathema-ci measure --out` "
                "(pip install mathema-ci); set MATHEMA_BADGES=on for the "
                "built-in writer, which a later release removes")


def core_badges_enabled() -> bool:
    """Whether `mathema badges` and the MCP `badges` tool run the badges:
    MATHEMA_BADGES set to on, 1, true or yes, in any case. Off when it is
    unset or holds anything else. The scoring functions in this module do
    not read it."""
    return os.environ.get("MATHEMA_BADGES", "").lower() in (
        "on", "1", "true", "yes")


# the extensions mathema's badge directory holds: it OWNS them, so one
# left behind by a rename (behavioural.json outliving the clarity
# rename) is pruned rather than served forever. A git-diff CI guard
# cannot catch a stale badge on its own, because nothing writes the
# file any more; a prune turns it into a visible deletion
_OWNED_BADGE_SUFFIXES = (".json", ".svg", ".txt", ".md")


def write_badges(scores: BadgeScores, out_dir: str) -> "tuple[list, list]":
    """Write the badge artifacts under `out_dir`: `triangle.txt` (the
    ASCII triangle), one shields JSON per badge, `triangle.svg`,
    `snapshot.json`, and `readme-snippet.md` (a paste-ready block for a
    consumer's README).

    mathema OWNS this directory: any badge-shaped file it did not write
    this run is deleted, so a renamed or retired badge cannot go on
    being served from a stale file. Files with other extensions, and
    anything in a subdirectory, are left alone. Returns
    `(written, pruned)` paths, so the removal is never silent.
    """
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    written = []

    def _put(name, text):
        path = os.path.join(out_dir, name)
        with open(path, "w") as fh:
            fh.write(text)
        written.append(path)

    _put("triangle.txt", render_triangle(scores.implementation, scores.intent,
                                         scores.clarity) + "\n")
    for dim, payload in shields_payloads(scores).items():
        _put(f"{dim}.json", json.dumps(payload, indent=2) + "\n")
    _put("triangle.svg", render_svg(scores) + "\n")
    _put("snapshot.json", json.dumps(ci_snapshot(scores), indent=2) + "\n")
    _put("readme-snippet.md", readme_snippet())

    keep = {os.path.abspath(p) for p in written}
    pruned = []
    for name in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, name)
        if (os.path.isfile(path) and name.endswith(_OWNED_BADGE_SUFFIXES)
                and os.path.abspath(path) not in keep):
            os.remove(path)
            pruned.append(path)
    return written, pruned


_DOCS_HOME = "https://mathema.tetrionlabs.com/"
_DOCS = _DOCS_HOME + "modes/badges/"
_MEANINGS = (
    ("implementation", "the share of statements reached by a test, a probe "
                       "or a derive proof, taken together",
     "#the-three-scores"),
    ("intent", "how much of what the code is meant to do is explicitly "
               "specified", "#the-three-scores"),
    ("clarity", "how much of each function's knowable behaviour its "
                "verified claims have pinned down", "#how-clarity-is-scored"),
    ("overall", "the area spanned by all three scores", "#the-triangle"),
)


def readme_snippet() -> str:
    """A paste-ready README block: the three shields and the triangle,
    centred, then what each score means, each linking to the section of
    the badge docs that defines it. The shields read the committed JSON by
    raw URL, so the consumer substitutes OWNER/REPO once."""
    raw = ("https://raw.githubusercontent.com/OWNER/REPO/main/"
           ".mathema/badges")
    shields = "\n".join(
        f'  <img src="https://img.shields.io/endpoint?url={raw}/{dim}.json" '
        f'alt="{dim}">'
        for dim, _why, _anchor in _MEANINGS if dim != "overall")
    rows = "\n".join(f"| [**{dim}**]({_DOCS}{anchor}) | {why} |"
                      for dim, why, anchor in _MEANINGS)
    return ('<p align="center">\n'
            f"{shields}\n"
            "</p>\n\n"
            "<!-- substitute OWNER/REPO above; the badges read the JSON "
            "committed under .mathema/badges/ -->\n\n"
            '<p align="center">\n'
            '  <img src=".mathema/badges/triangle.svg" '
            'alt="mathema triangle" width="360">\n'
            "</p>\n\n"
            "| score | what it measures |\n|:---|:---|\n"
            f"{rows}\n\n"
            f"[ [mathema]({_DOCS_HOME}) ] know what your code actually "
            "does\n")
