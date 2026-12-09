# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Policy claims: what a function does with a value that is not there.

A policy claim names a kind of missing input, a parameter or a path
from one, optionally one member, and one of five behaviours:

    missing(f, x) propagates
    absent(f, x) raises(TypeError)
    missing(f, xs, null) drops
    absent(f) raises
    assuming count(xs) >= 1, missing(f, xs) drops
    absent(f, o.note) raises(TypeError)
    absent(f, d.note, unset) drops
    missing(f, o.lines[*].qty) propagates

On a path, absence has two members: `null`, the field or key holding
`None`, and `unset`, a key left out, an index past the end or a step
below an absent object.

`absent` is the object itself not there (a `None` argument); `missing`
is a hole in a slot (`nan`, a `None` element, `pd.NA`). The behaviours
are counted in no-value slots (`_missing_policy`): `raises`, `drops`,
`propagates`, `converts`, `introduces`. Without a parameter the claim
covers every parameter that admits the kind; without a member, every
member of the class; with a premise, only the calls whose inputs meet
it, so two premised rows can state one behaviour each for calls the
premises partition.

A policy claim is decided on the calls the function already made in the
same check (value claims, their companions, a proof that executed every
point), and on a floor of its own only for a parameter and member no
other claim executed. A raise at a missing value is that value's only
when the same call with it present runs (`_missing_policy.blame`);
where f raises with it present too, on every draw of the other
arguments tried, the call decides nothing, and a row no other call
decides is unknown. A row's source says where it came from: `stated` by
the author, `derived` from a guard in the body or from a library's
policy row the body calls, `default` for a kind the type alone admits
(a hole propagates, an absence raises), `observed` for a kind the
author admitted, where there is no default.
"""
from __future__ import annotations

import contextvars
import re
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

BEHAVIOURS = ("raises", "drops", "propagates", "converts", "introduces")
KINDS = ("missing", "absent")

#: the word each kind is also spelled
_KIND_WORDS = {"missing": "missing", "∅": "missing", "absent": "absent",
               "None": "absent"}
#: the older predicate words, read as the behaviour they name
_BEHAVIOUR_WORDS = {**{b: b for b in BEHAVIOURS}, "removed": "drops"}

#: a parameter, or a path from one (`o.note`, `o.lines[*].qty`)
_TARGET = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[(?:\d+|\*)\])*"
_SELECTOR = re.compile(
    r"^\s*(?P<kind>missing|absent|∅|None)\s*\(\s*f\s*"
    rf"(?:,\s*(?P<param>{_TARGET})\s*(?:,\s*(?P<member>[A-Za-z_][\w:]*)\s*)?)?\)"
    r"(?:\s+(?P<behaviour>[a-z]+)(?:\s*\(\s*(?P<exc>[A-Za-z_][\w.]*)\s*\))?)?\s*$")
_PREDICATE = re.compile(
    r"^\s*(?P<kind>missing|absent)_(?P<behaviour>[a-z]+)\s*\(\s*f\s*"
    rf"(?:,\s*(?P<param>{_TARGET})\s*(?:,\s*(?P<member>[A-Za-z_][\w:]*)\s*)?)?\)\s*$")


@dataclass(frozen=True)
class Policy:
    """One policy claim: the kind, the parameter (None for every
    parameter), the member (None for the whole class), the behaviour
    (None when no word states it), the exception a `raises` names, the
    premise its calls must meet, and where it came from."""
    kind: str
    parameter: "str | None" = None
    member: "str | None" = None
    behaviour: "str | None" = None
    exception: "str | None" = None
    premise: str = ""
    source: str = "stated"


def parse_policy(text: str) -> "Policy | None":
    """Intent:
        The policy a claim's text states, in the selector form
        (`missing(f, x) propagates`, `absent(f, x) raises(TypeError)`)
        or a predicate form (`missing_propagates(f, x)`), with an
        optional `assuming ...,` premise in front; None when the text is
        no policy claim.
    """
    body = (text or "").strip()
    premise = ""
    m = re.match(r"^\s*assuming\s+(?P<premise>.+?),\s*(?P<rest>(missing|absent|∅|None)"
                 r"(_[a-z]+)?\s*\(\s*f\b.*)$", body)
    if m:
        premise, body = m.group("premise").strip(), m.group("rest").strip()
    found = _SELECTOR.match(body)
    if found is None:
        found = _PREDICATE.match(body)
        if found is None:
            return None
    words = found.groupdict()
    behaviour = words.get("behaviour")
    if behaviour is not None:
        behaviour = _BEHAVIOUR_WORDS.get(behaviour)
        if behaviour is None:
            return None
    kind = _KIND_WORDS[words["kind"]]
    return Policy(kind=kind, parameter=words.get("param"), member=words.get("member"),
                  behaviour=behaviour, exception=words.get("exc"), premise=premise)


def policy_text(policy: Policy, premise: bool = True) -> str:
    """The canonical text of a policy claim, the selector form:
    `missing(f, xs, null) raises(TypeError)`, with `assuming ...,` in
    front when it has a premise."""
    target = "f" + (f", {policy.parameter}" if policy.parameter else "") + \
        (f", {policy.member}" if policy.member else "")
    word = ""
    if policy.behaviour:
        word = " " + policy.behaviour + (f"({policy.exception})"
                                         if policy.exception else "")
    text = f"{policy.kind}({target}){word}"
    if premise and policy.premise:
        text = f"assuming {policy.premise}, {text}"
    return text


# --- the calls one check made --------------------------------------------

@dataclass
class Call:
    """One call at a missing input: its arguments by name, what it
    returned or raised, and the claim that made it."""
    point: dict
    output: object = None
    raised: "str | None" = None
    claim: "str | None" = None
    # `[(param or path, kind, member), ...]` the call held, when the
    # route that made it knew the paths its claim binds
    keys: "list | None" = None
    # the behaviour read by refilling the hole, when the route did
    behaviour: "str | None" = None
    # a call that returned a value no fill of the hole changed: evidence
    # against raises and propagates only
    indifferent: bool = False
    # the arguments as the call was first made, where this call is one
    # member's reading of it with the other members filled
    origin: "dict | None" = None
    # `(point, output, raised)`: for a raise, the same call with the
    # missing inputs it is blamed on present, where f did not raise
    present: "tuple | None" = None
    # for a raise that stayed with every missing input present on every
    # draw tried, the other arguments it stayed with: the call decides
    # nothing
    others: "tuple | None" = None


@dataclass
class Batch:
    """Every call at a missing input one check made, and how many draws
    each claim ran."""
    calls: list = field(default_factory=list)
    draws: dict = field(default_factory=dict)
    origins: dict = field(default_factory=dict)
    # the calls where f gave None back from present inputs
    introduced: list = field(default_factory=list)
    # the calls that answered otherwise when made again, as `(point,
    # first answer, second answer)`, each answer `(output, raised)`
    unrepeatable: list = field(default_factory=list)
    # the calls whose raise stayed with every missing input present
    # (`Call.others`), which decide nothing
    undecided: list = field(default_factory=list)
    # what f did at a missing value a claim's type clause admits, run at
    # the claim's points: `{(param, kind): {word: [outcome, ...]}}`, said
    # on the parameter's policy row (`at nan: returns 0.0`)
    observed: dict = field(default_factory=dict)


_BATCH: contextvars.ContextVar = contextvars.ContextVar("mathema_policy_batch",
                                                        default=None)
_CLAIM: contextvars.ContextVar = contextvars.ContextVar("mathema_policy_claim",
                                                        default=None)


@contextmanager
def batch():
    """The batch of calls the enclosing check collects into; a new one
    only at the outermost check."""
    current = _BATCH.get()
    if current is not None:
        yield current
        return
    token = _BATCH.set(Batch())
    try:
        yield _BATCH.get()
    finally:
        _BATCH.reset(token)


def active_batch() -> "Batch | None":
    return _BATCH.get()


#: set while a claim whose remit is the mathematics alone
#: (`derive:math_only`) is adjudicated: the calls it makes are filed
#: nowhere
OUTSIDE_REMIT: contextvars.ContextVar = contextvars.ContextVar(
    "mathema_policy_outside_remit", default=False)


@contextmanager
def claim_scope(name: "str | None"):
    """Calls made inside are filed under the claim `name`."""
    token = _CLAIM.set(name)
    try:
        yield
    finally:
        _CLAIM.reset(token)


def record_call(point: dict, output=None, raised: "str | None" = None,
                keys: "list | None" = None, behaviour: "str | None" = None,
                indifferent: bool = False, origin: "dict | None" = None,
                present: "tuple | None" = None, others: "tuple | None" = None) -> None:
    """File one call at a missing input into the active batch, under
    `undecided` when `others` names the arguments its raise stayed with."""
    current = _BATCH.get()
    if current is None or OUTSIDE_REMIT.get():
        return
    made = Call(dict(point), output, raised, _CLAIM.get(),
                list(keys) if keys is not None else None, behaviour,
                indifferent, dict(origin) if origin is not None else None,
                present, tuple(others) if others is not None else None)
    (current.undecided if others is not None else current.calls).append(made)


def record_observed(param: str, kind: str, word: str, outcome: str) -> None:
    """File what f did (`returns 0.0`, `raises ValueError`) at the missing
    value `word` of `param` that a claim's type clause admits, for the
    parameter's policy row of `kind` to report."""
    current = _BATCH.get()
    if current is None or OUTSIDE_REMIT.get():
        return
    seen = current.observed.setdefault((param, kind), {}).setdefault(word, [])
    if outcome not in seen:
        seen.append(outcome)


def observed_words(current: "Batch | None", param: str, kind: str) -> str:
    """`at nan: returns 0.0`, one clause per missing value of `param`'s
    `kind` that a claim's type clause admits and f was run at, each
    outcome it gave there; empty where none was run."""
    if current is None:
        return ""
    seen = current.observed.get((param, kind)) or {}
    return "; ".join(f"at {word}: {' or '.join(outcomes)}"  # :draft
                     for word, outcomes in seen.items() if outcomes)


def record_unrepeatable(point: dict, first: tuple, second: tuple) -> None:
    """File a call that answered otherwise when made again."""
    current = _BATCH.get()
    if current is not None and not OUTSIDE_REMIT.get():
        current.unrepeatable.append((dict(point), first, second))


def unrepeated_witness(current: "Batch | None") -> "str | None":
    """The first call the batch made twice with two answers, as a witness:
    `x = nan, y = 0.5: f returned 0.31, then 0.74`."""
    from ._missing_words import point_shown, value_shown
    if current is None or not current.unrepeatable:
        return None
    point, first, second = current.unrepeatable[0]

    def said(answer) -> str:
        return f"raised {answer[1]}" if answer[1] else f"returned {value_shown(answer[0])}"
    then = said(second)
    if not first[1] and not second[1]:
        then = value_shown(second[0])
    return f"{point_shown(point)}: f {said(first)}, then {then}"


def record_introduced(point: dict) -> None:
    """File one call where f gave None back from present inputs."""
    current = _BATCH.get()
    if current is None or OUTSIDE_REMIT.get():
        return
    current.introduced.append(Call(dict(point), None, None, _CLAIM.get()))


def note_draws(claim: str, n: "int | None", origin: "dict | None") -> None:
    """Remember how many draws a claim ran, and who admitted each kind
    for each parameter it bound."""
    current = _BATCH.get()
    if current is None:
        return
    if n:
        current.draws[claim] = max(n, current.draws.get(claim, 0))
    for p, kinds in (origin or {}).items():
        for kind, who in kinds.items():
            if current.origins.get((p, kind), "type") == "type":
                current.origins[(p, kind)] = who


# --- evidence --------------------------------------------------------------

def _members_in(value, kind: str) -> list:
    """The member words of `kind` a value holds."""
    from ._missing_policy import no_value_slots
    return list(dict.fromkeys(s.member for s in no_value_slots(value).slots
                              if s.kind == kind))


def _in_region(premise: str, call: "Call") -> bool:
    """Whether a call is evidence for a row with `premise`: the call as
    first made meets it, and so does the member's reading of it; a
    reading that leaves the region is inconclusive for the row."""
    if not _premise_holds(premise, call.point):
        return False
    return call.origin is None or _premise_holds(premise, call.origin)


def _left_region(premise: str, call: "Call") -> bool:
    """Whether a member's reading of a call lies on the other side of
    `premise` from the call as first made."""
    return call.origin is not None and \
        _premise_holds(premise, call.point) != _premise_holds(premise, call.origin)


def _premise_holds(premise: str, point: dict) -> bool:
    """Whether a call's inputs meet a policy's premise (`count(xs) >= 1`),
    read in the claim's own words over the arguments as the claim sees
    them; a premise that cannot be read at this point is not met."""
    if not premise:
        return True
    from ._scan import dunder_name
    if dunder_name(premise) is not None:
        return False
    from ._linalg_eval import FUNCTIONS, as_array
    # `len` counts every slot, `count` the value slots
    env = {"len": len, **FUNCTIONS, **{p: as_array(v) for p, v in point.items()}}
    try:
        return bool(eval(compile(premise, "<premise>", "eval"),
                         {"__builtins__": {}}, env))
    except Exception:
        return False


def _keys(call: Call) -> list:
    """`[(param or path, kind, member), ...]` a call held."""
    from ._missing_policy import keys_of
    return call.keys if call.keys is not None else keys_of(call.point)


def _members_at(call: Call, param: str, kind: str) -> list:
    """The member words of `kind` a call held at a parameter or a path
    (`o.note`), each once."""
    return list(dict.fromkeys(m for q, k, m in _keys(call) if q == param and k == kind))


def _relevant(calls: list, param: str, kind: str, member: "str | None",
              premise: str) -> list:
    out = []
    for c in calls:
        members = _members_at(c, param, kind)
        if (member in members if member else members) and _in_region(premise, c):
            out.append(c)
    return out


def _behaviour_of(call: Call) -> str:
    from ._missing_policy import classify_call, unseen_kinds
    if call.behaviour is not None:
        return call.behaviour
    return classify_call(call.point, call.output, call.raised,
                         unseen_kinds(call.point, _keys(call)))


#: the module namespace of the function under check, where an exception
#: name a call raised or a row states is looked up
_SCOPE: contextvars.ContextVar = contextvars.ContextVar("mathema_policy_scope",
                                                        default=None)


@contextmanager
def exceptions_of(fn):
    """Exception names read inside are looked up in `fn`'s module."""
    token = _SCOPE.set(getattr(fn, "__globals__", None) or {})
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _exception_type(name: str, scope: "dict | None" = None):
    """The exception class a name stands for: a builtin, one the
    function's module (`scope`, else the one under check) reaches
    (`MissingInput`, `np.linalg.LinAlgError`), or one a dotted name
    imports (`numpy.linalg.LinAlgError`); None for anything else."""
    import builtins
    import importlib
    head, *rest = name.split(".")
    found = getattr(builtins, head, None) if not rest else None
    if found is None:
        found = (scope if scope is not None else _SCOPE.get() or {}).get(head)
        for part in rest:
            found = getattr(found, part, None)
    if found is None and rest:
        module_name, _, attr = name.rpartition(".")
        try:
            found = getattr(importlib.import_module(module_name), attr, None)
        except Exception:
            found = None
    return found if isinstance(found, type) and issubclass(found, BaseException) else None


def guard_is_read(guard) -> bool:
    """Intent:
        Whether a guard proves what it says: any guard that does not raise, and
        a raising one whose path was read as raising its class.
    """
    return guard is not None and (guard[0] != "raises"
                                  or (len(guard) > 3 and guard[3] is not None))


def _assuming(guard, meta: dict) -> str:  # :draft
    """Intent:
        The words for the annotations a guard's reading took as types,
        ", assuming y is a float, as annotated", empty when it took none;
        the same assumptions are recorded on the row as
        `meta["mathema.assumptions"]["annotations"]`.
    """
    assumed = list(guard[4]) if guard is not None and len(guard) > 4 else []
    if not assumed:
        return ""
    meta.setdefault("mathema.assumptions", {})["annotations"] = assumed
    return ", assuming " + " and ".join(assumed)  # :draft


def _guard_raises_the_claimed(guard, expected: "str | None", fn) -> bool:
    """Intent:
        Whether a guard's behaviour meets a stated `raises(...)`: the guard's
        path was read as raising one class (`guard_is_read`), and when the
        statement names a class, the class the guard raises is the claimed
        class or a subclass of it, compared as classes.
    """
    if guard[0] != "raises":
        return True
    cls = guard[3] if len(guard) > 3 else None
    if cls is None:
        return False
    if expected is None:
        return True
    from .conjecture import _resolve_exception_type
    try:
        claimed = _resolve_exception_type(expected, fn)
    except Exception:
        claimed = None
    return claimed is not None and issubclass(cls, claimed)


def _raised_matches(raised: "str | None", expected: "str | None") -> bool:
    """Whether an exception name is the one a `raises(...)` names, or a
    subclass of it, as the long form `raises(f(x), E)` reads it."""
    if expected is None or raised is None:
        return True
    if raised == expected.rsplit(".", 1)[-1]:
        return True
    got, want = _exception_type(raised), _exception_type(expected)
    return got is not None and want is not None and issubclass(got, want)


def _floor_points(fn, facts, param: str, kind: str, members: list,
                  domain: dict, cj=None) -> list:
    """The points a policy row runs on its own: each member of the kind
    at `param` (as the whole value for a scalar, in the floor's
    degenerate vectors for a vector, inside a column of the floor's
    tables for a table), the other parameters drawn inside their
    domains."""
    import random

    from . import _floor
    from ._sampling import _RNG_SEED
    from .domain import member as member_sentinel, realise_sentinel
    from .probing import _synth
    from .runtime_types import SEQUENCE_KINDS
    rng = random.Random(_RNG_SEED)
    kinds = {p: facts.param_kinds.get(p, "unknown") for p in facts.params}
    from .probing import signature_defaults
    defaulted = signature_defaults(fn)
    others = _past_guards(fn, facts, param, domain, {
        q: _synth(k, rng, (domain or {}).get(q)) for q, k in kinds.items()
        if q != param and q not in defaulted})
    values: list = []
    container = kinds.get(param) in SEQUENCE_KINDS
    if kind == "absent":
        values = [None]
    elif kinds.get(param) == "table":
        from .conjecture import _table_columns
        holes = [v for w in members for v in realise_sentinel(member_sentinel(w))]
        bound = (domain or {}).get(param)
        (length,) = _floor.sizes(bound, rng, (3, 3))
        base = {c: [_synth("float", rng, bound) for _ in range(length)]
                for c in _table_columns(param, cj, facts)}
        for item in _floor.table_floor(holes):
            made = item(base)
            if made is not None and not isinstance(made, _floor._Absent):
                values.append(made)
    elif container:
        holes = [v for w in members for v in realise_sentinel(member_sentinel(w))]
        bound = (domain or {}).get(param)
        (length,) = _floor.sizes(bound, rng, (3, 3))
        base = _synth("sequence", rng, bound, length=length)
        for item in _floor.vector_floor(holes, admits_zero=False,
                                        length_free=not any(_floor.fixed_sizes(bound))):
            made = item(base)
            if made is not None and not isinstance(made, _floor._Absent) \
                    and any(_members_in(made, "missing")):
                values.append(made)
    else:
        values = [v for w in members for v in realise_sentinel(member_sentinel(w))]
    order = list(facts.params)
    # the other parameters as drawn, then each scalar one at its corners
    variants = [others] + [v for v in ({**others, q: end} for q in others
                                       for end in _corners((domain or {}).get(q))
                                       if kinds.get(q) not in SEQUENCE_KINDS)
                           # a corner one of f's guards refuses is outside
                           # the working domain
                           if _past_guards(fn, facts, param, domain, v) is v]
    return [{q: point[q] for q in sorted(point, key=lambda q: order.index(q)
                                          if q in order else len(order))}
            for point in ({**base, param: v} for v in values for base in variants)]


def _corners(bound) -> list:
    """The finite ends of a scalar domain that lie inside it."""
    import math

    from .domain import bound_to_sympy_set, domain_contains
    if bound is None or getattr(bound, "dims", ()):
        return []
    try:
        import sympy
        region = bound_to_sympy_set(bound)
        ends = [float(region.inf), float(region.sup)]
        integral = bool(region.is_subset(sympy.S.Integers))
    except Exception:
        return []
    out = []
    for end in ends:
        if math.isinf(end):
            continue
        value = int(end) if integral else end
        if domain_contains(value, bound) and value not in out:
            out.append(value)
    return out


def _run_floor(fn, facts, points: list, domain: "dict | None" = None) -> list:
    """The calls f makes at `points`, each read by `_missing_policy.read_call`:
    a raise filed only under the missing inputs it is theirs, a call whose
    raise stayed with every missing input present on every draw tried
    marked undecided (`others`), and, with the claim's `domain`, a call
    at a hole read by refilling it: one call per hole member; a call
    whose refill is inconclusive or not repeatable is left out, and one
    indifferent to the slot is filed as a drop marked indifferent."""
    from ._missing_policy import (INCONCLUSIVE, INDIFFERENT, NOT_REPEATABLE, UNDECIDED,
                                  read_call)
    from .conjecture import _fill_value
    from .probing import _pinned_float_env
    from .runtime_types import calling
    call = calling(fn, facts)

    from .conjecture import _call_by_name

    def call_at(point: dict):
        try:
            with _pinned_float_env():
                return _call_by_name(call, point), None
        except Exception as exc:
            return None, type(exc).__name__
    from ._missing_policy import record_fills
    fills = ({**{p: fill for p in facts.params
                 if (fill := _fill_value((domain or {}).get(p))) is not None},
              **record_fills(fn, [p for p in facts.params if not domain.get(p)])}
             if domain is not None else {})
    presence = _presence(fn, facts, domain)
    out = []
    for point in points:
        value, raised = call_at(point)
        for r in read_call(call_at, point, value, raised, fills, presence,
                           refills=bool(fills)):
            if r.behaviour == NOT_REPEATABLE:
                record_unrepeatable(r.at, (value, raised), (r.output, r.raised))
            if r.behaviour in (INCONCLUSIVE, NOT_REPEATABLE):
                continue
            if r.behaviour == UNDECIDED:
                out.append(Call(r.at, r.output, r.raised, None, others=r.others))
                continue
            out.append(Call(r.at, r.output, r.raised, None, r.keys,
                            "drops" if r.behaviour == INDIFFERENT else r.behaviour,
                            r.behaviour == INDIFFERENT, r.origin, present=r.present))
    return out


def _presence(fn, facts, domain: "dict | None"):
    """How the raise check draws f's arguments present: each parameter
    at its kind, inside the claim's `domain`, a defaulted one left as the
    call gave it."""
    from ._missing_policy import Presence
    from .probing import signature_defaults
    defaulted = signature_defaults(fn)
    return Presence({p: facts.param_kinds.get(p, "unknown") for p in facts.params
                     if p not in defaulted}, dict(domain or {}))


def _present_calls(fn, facts, domain: dict, draws: int = 24) -> list:
    """Calls of f at inputs with nothing missing, each parameter drawn
    inside its domain, for what the result may be."""
    import random

    from ._sampling import _RNG_SEED
    from .probing import _synth, inputs_missing, signature_defaults
    rng = random.Random(_RNG_SEED + 3)
    defaulted = signature_defaults(fn)
    kinds = {p: facts.param_kinds.get(p, "unknown") for p in facts.params
             if p not in defaulted}
    points = []
    for _ in range(draws):
        point = {q: _synth(k, rng, (domain or {}).get(q)) for q, k in kinds.items()}
        if not inputs_missing(point.values()):
            points.append(point)
    return _run_floor(fn, facts, points)


def _base_claim(name: str) -> str:
    """A row's claim name as its author wrote it: `c0[float]` for the
    companion of a chained comparison's link `c0[link1][float]`."""
    return re.sub(r"\[link\d+\]", "", name or "")


def _and(words: list) -> str:
    """`a`, `a and b`, `a, b and c`."""
    words = list(words)
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def _on_draws(calls: list, current: "Batch | None") -> str:
    """Whose draws made the calls: `on the 43 draws of c[float]`, the
    claim named as its author wrote it."""
    bases = list(dict.fromkeys(_base_claim(c.claim) for c in calls if c.claim))
    draws = current.draws if current else {}

    def count(base: str) -> int:
        # the count the claim's own row prints, else its parts' largest
        if base in draws:
            return draws[base]
        return max((n for k, n in draws.items() if _base_claim(k) == base), default=0)
    if len(bases) == 1:
        n = count(bases[0])
        return f"on the {n} draws of {bases[0]}" if n else f"on the draws of {bases[0]}"
    roots = list(dict.fromkeys(b.split("[", 1)[0] for b in bases))
    if len(roots) == 1 and bases:
        n = max([count(b) for b in bases] + [count(roots[0])])
        return f"on the {n} draws of {roots[0]}" if n else f"on the draws of {roots[0]}"
    if bases:
        return "on the draws of " + _and(bases)
    return f"on {len(calls)} call{'s' if len(calls) != 1 else ''}"


def _at(call: Call, param: "str | None") -> str:
    """The point of a call as the record shows it, the one parameter
    alone when it names one: `x = None`, `xs = [null, 0.609]`, and what
    a path reached when it names one: `d.note unset`."""
    from ._missing_policy import is_path
    from ._missing_words import path_shown, point_shown
    if param and is_path(param):
        found = next(((k, m) for q, k, m in _keys(call) if q == param), None)
        if found is not None:
            return path_shown(param, found[1], call.point, found[0])
    if param and param in call.point:
        return point_shown({param: call.point[param]})
    return point_shown(call.point)


def _confirmed(calls: list, current: "Batch | None", floor: bool,
               param: "str | None" = None) -> str:
    """The clause every bracket ends with: `confirmed on the 43 draws of
    c[float]`, or `confirmed by calling f at x = None` for calls made for
    the row alone."""
    if floor:
        points = list(dict.fromkeys(_at(c, param) for c in calls))
        shown = points[:3] + ([f"{len(points) - 3} more"] if len(points) > 3 else [])
        return f"confirmed by calling f at {_and(shown)}"
    return "confirmed " + _on_draws(calls, current)


def _witness(call: Call, param: "str | None" = None) -> str:
    """The call in Python spelling and what f did there. A raise is shown
    beside the call with its missing inputs present: `f(None) raises
    TypeError; f("ab") returns "AB"`, `f(language=0.71, name=None) raises
    AttributeError; with name="ab" it returns "AB"`. A value given back:
    `f(nan) returns 1.0`, `f(rate=nan, n=3) returns 1.0`. A path names
    its parameter and what it reached: `f(trade) with trade.memo = null
    raises TypeError`, `f(d) with d.note unset raises KeyError`."""
    from ._missing_policy import is_path
    from ._missing_words import call_shown, value_shown
    did = (f"raises {call.raised}" if call.raised
           else f"returns {value_shown(call.output)}")
    if param and is_path(param):
        root = re.match(r"[A-Za-z_]\w*", param)
        reached = re.sub(r" \((absent|hole)\)$", "", _at(call, param))
        return f"f({root.group(0) if root else param}) with {reached} {did}"
    if call.raised:
        return f"{call_shown(call.point)} {did}{_present_words(call)}"
    return f"{call_shown(call.point)} {did}"


def _present_words(call: Call) -> str:
    """`; f(1.0) returns 1.0`, or `; with x=1.0 it returns 1.0` where f
    takes other arguments: the call a raise was read against, its
    missing inputs present and every other argument as it was; empty
    where there is none."""
    from ._missing_words import _param_value, call_shown, value_shown
    if not call.raised or not call.present:
        return ""
    at, output, raised = call.present
    did = f"raises {raised}" if raised else f"returns {value_shown(output)}"
    if len(at) == 1:
        return f"; {call_shown(at)} {did}"
    held = dict.fromkeys(q for q, _k, _m in _keys(call))
    shown = {q: at[q] for q in held if q in at}
    if not shown:
        return ""
    words = ", ".join(f"{q}={_param_value(v)}" for q, v in shown.items())
    return f"; with {words} it {did}"


def _split_undecided(calls: list) -> tuple:
    """`(decided, undecided)`: the calls apart from those whose raise
    stayed with every missing input present (`Call.others`)."""
    return ([c for c in calls if c.others is None],
            [c for c in calls if c.others is not None])


def _undecided_at(current: "Batch | None", param: str, kind: str,
                  member: "str | None" = None) -> list:
    """The batch's undecided calls at a missing `param` (at `member`)."""
    return [c for c in (current.undecided if current else [])
            if (member in _members_at(c, param, kind) if member
                else _members_at(c, param, kind))]


def _undecided_reason(call: Call, param: str, kind: str) -> str:
    """Why an undecided call says nothing about `param`: `f raised
    AttributeError at name = None and again with name present, on every
    draw of language tried, so the raise is not name's and nothing says
    what f does at name = None`."""
    what = f"{param} = None" if kind == "absent" else f"a missing {param}"
    tried = (f"on every draw of {_and(list(call.others))} tried" if call.others
             else f"at every present {param} tried")
    return (f"f raised {call.raised} at {_at(call, param)} and again with {param} "
            f"present, {tried}, so the raise is not {param}'s and nothing says what "
            f"f does at {what}")


def _undecided_next(call: Call, param: str, kind: str) -> str:
    """The step that lets an undecided row be read: the other arguments
    bound to values f runs on."""
    what = f"{param} = None" if kind == "absent" else f"a missing {param}"
    if not call.others:
        return ""
    return (f"bind {_and(list(call.others))} in a claim to values f runs on, so f can "
            f"be read at {what}")


def _in_slot(call: Call, param: str, kind: str) -> bool:
    from ._missing_words import _in_slot as held_in_slot
    return kind == "missing" and held_in_slot(call.point.get(param))


def _entry(call: Call, param: str, kind: str) -> str:
    """`nan in, 1.0 out`, `a null slot in, TypeError`."""
    from ._missing_policy import is_path
    from ._missing_words import value_shown
    member = (_members_at(call, param, kind) or ["?"])[0]
    out = call.raised if call.raised else f"{value_shown(call.output)} out"
    if is_path(param):
        return f"{_at(call, param)}, {out}"
    if _in_slot(call, param, kind):
        return f"a {member} slot in, {out}"
    return f"{member} in, {out}"


def _decide(calls: list) -> dict:
    """`{behaviour: first call}` over the calls."""
    seen: dict = {}
    for c in calls:
        seen.setdefault(_behaviour_of(c), c)
    return seen


def _hole_column(calls: list, param: str) -> "str | None":
    """The one column of a table parameter every call's holes sit in,
    or None."""
    from ._missing_policy import _hole_word, _table_columns
    columns: set = set()
    for c in calls:
        cols = _table_columns(c.point.get(param))
        if cols is None:
            return None
        columns |= {k for k, cells in cols.items()
                    if any(_hole_word(v) is not None for v in cells)}
    return next(iter(columns)) if len(columns) == 1 else None


def _count_class(value, column: "str | None") -> "str | None":
    """`>= 1` when a container still holds a value slot (in `column` for
    a table), `== 0` when every slot is a hole, None for a scalar."""
    from ._missing_policy import _hole_word, _table_columns, no_value_slots
    if column is not None:
        cells = (_table_columns(value) or {}).get(column) or []
        return ">= 1" if any(_hole_word(v) is None for v in cells) else "== 0"
    slots = no_value_slots(value)
    if slots.shape == ():
        return None
    return ">= 1" if slots.count() < slots.capacity() else "== 0"


def _cases(calls: list, param: str, kind: str, member: "str | None" = None,
           admitted: "list | None" = None) -> "list | None":
    """Intent:
        The policy rows that state what `calls` did at a missing `param`,
        one per (member, count class) observed: a member that behaves one
        way at every count is one row, one that behaves one way while
        values remain and another when every slot is a hole is a premised
        pair (`assuming count(xs) >= 1, ...` beside `assuming count(xs) ==
        0, ...`, a frame's count naming its column), and members that all
        behave alike share one row without a member, unless `member`
        names one or some member of `admitted` was not seen. None when
        some case holds more than one behaviour.
    """
    column = _hole_column(calls, param)

    def classes_by(classify) -> "dict | None":
        seen: dict = {}
        for c in calls:
            members = _members_at(c, param, kind)
            if len(members) != 1:
                continue
            cls = classify(c.point.get(param)) if kind == "missing" else None
            b = _behaviour_of(c)
            seen.setdefault(members[0], {}).setdefault(cls, set()).add(
                (b, c.raised if b == "raises" else None))
        if not seen or any(len(ways) > 1 for classes in seen.values()
                           for ways in classes.values()):
            return None
        return seen

    # a count premise first; where the count cannot tell the cases apart
    # (`[null]` and `[null, null]` both have no value slot), a length one
    seen = classes_by(lambda v: _count_class(v, column))
    count = f"count({param}.{column})" if column else f"count({param})"
    order: tuple = (">= 1", "== 0")
    if seen is None and not column:
        seen = classes_by(lambda v: None if _count_class(v, None) is None
                          else ("== 1" if len(v) == 1 else ">= 2"))
        count, order = f"len({param})", ("== 1", ">= 2")
    if seen is None:
        return None
    per_member: dict = {}
    for m, classes in seen.items():
        ways = {cls: next(iter(w)) for cls, w in classes.items()}
        if len(set(ways.values())) == 1:
            per_member[m] = ((None,) + next(iter(ways.values())),)
        else:
            per_member[m] = tuple((cls,) + ways[cls] for cls in order if cls in ways)
    alike = len(set(per_member.values())) == 1
    groups: list
    if member is not None:
        groups = [(member, next(iter(per_member.values())))] if alike else []
    elif alike and (admitted is None or set(per_member) >= set(admitted)):
        groups = [(None, next(iter(per_member.values())))]
    else:
        groups = list(per_member.items())
    if not groups:
        return None
    out = []
    for m, rows in groups:
        for cls, b, exc in rows:
            out.append(Policy(kind=kind, parameter=param, member=m, behaviour=b,
                              exception=exc, premise=f"{count} {cls}" if cls else ""))
    return out


from ._missing_words import options  # noqa: E402


def _state_clause(policies: list, condition: str) -> str:
    """`<condition>, state: <claim>` for one claim, `<condition>, write
    these claims: (1) <a> (2) <b>` for several: the condition first, the
    claims last, after a colon."""
    from ._missing_words import numbered
    texts = [policy_text(p) for p in policies]
    if len(texts) == 1:
        return f"{condition}, state: {texts[0]}"
    return numbered(f"{condition}, write these claims", texts)


# --- a stated policy claim ------------------------------------------------

def none_default_misspecified(fn, params: "list | None" = None) -> "str | None":
    """Why a parameter annotated with a type that has no None, yet
    defaulting to None, leaves its absence undecided (`x: float = None`),
    or None: the sentence for the first such parameter."""
    import inspect
    import typing
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for p, param in sig.parameters.items():
        if params is not None and p not in params:
            continue
        ann = param.annotation
        if param.default is not None or ann is inspect.Parameter.empty:
            continue
        if isinstance(ann, str):
            text = ann
            if any(w in text for w in ("None", "Optional", "Any", "object")):
                continue
        else:
            if ann in (typing.Any, object) or _admits_none(ann):
                continue
            from ._annotation_text import annotation_text
            text = annotation_text(ann)
        return (f"{p} is annotated {text} but defaults to None; annotate it "
                f"Optional[{text}] or change the default")
    return None


def adjudicate(cj, fn, facts, domain: dict, derived: "dict | None" = None):
    """Intent:
        The row for one stated policy claim `cj` (relation `policy`),
        decided on the calls the check already made, or by calling f
        where none reached the parameter and member it names: `holds`
        when every call behaves as it says, `proven` when a guard in the
        body also says so, `falsified` with the executed witness
        otherwise, `unknown` with the reason when no call could decide
        it.
    """
    from .records import Probe
    stated = parse_policy((f"{cj.assuming}, " if cj.assuming else "")
                          + f"{cj.lhs} {cj.rhs}".strip())
    statement = policy_text(stated)
    current = active_batch()
    meta = {"mathema.policy": {"kind": stated.kind, "parameter": stated.parameter,
                               "member": stated.member, "behaviour": stated.behaviour,
                               "exception": stated.exception, "premise": stated.premise,
                               "source": "stated"}}

    def unknown(reason: str):
        meta["mathema.policy"]["reason"] = reason
        return Probe(cj.name, statement, "unknown", route="probe:counterfactual",
                     note=reason, meta=meta)

    if stated.kind == "absent" and stated.parameter is None \
            and stated.behaviour == "introduces":
        return _adjudicate_return(cj, fn, stated, statement, current, meta, unknown)
    misspecified = none_default_misspecified(
        fn, [stated.parameter] if stated.parameter else None) \
        if stated.kind == "absent" else None
    if stated.member == "unset" and stated.parameter and not _is_path(stated.parameter):
        from .domain import unset_refusal
        misspecified = unset_refusal(stated.parameter)
    if misspecified:
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=misspecified, meta={**meta, "mathema.invalid_conjecture": True})
    params = [stated.parameter] if stated.parameter else [
        p for p in facts.params if _admits(fn, p, stated.kind)]
    rows_calls: list = []
    undecided: list = []
    floor = False
    for p in params:
        found = _relevant(current.calls if current else [], p, stated.kind,
                          stated.member, stated.premise)
        if not found and _is_path(p) and stated.kind == "absent" \
                and stated.member in (None, "null"):
            # an optional field of a record parameter: called with it None
            from ._missing_policy import path_root
            points = [pt for q, pt in _field_floor(fn, facts, path_root(p), domain)
                      if q == p and _premise_holds(stated.premise, pt)]
            found = _run_floor(fn, facts, points)
            floor = floor or bool(found)
        elif not found and not _is_path(p):
            members = [stated.member] if stated.member else _members_of(fn, p, stated.kind)
            points = [pt for pt in _floor_points(fn, facts, p, stated.kind, members,
                                                 domain, cj)
                      if _premise_holds(stated.premise, pt)]
            found = _run_floor(fn, facts, points, domain or {})
            floor = floor or bool(found)
        found, unread = _split_undecided(found)
        undecided += [(p, c) for c in unread + _undecided_at(
            current, p, stated.kind, stated.member) if _in_region(stated.premise, c)]
        # a call read at another draw of the other arguments is evidence
        # only where that draw meets the premise too
        rows_calls += [(p, c) for c in found if c.origin is not None
                       or _premise_holds(stated.premise, c.point)]
    if (stated.behaviour or "") in ("drops", "converts", "introduces"):
        # a call indifferent to the slot breaks only raises and
        # propagates: a hole read as a fixed value is consistent with the
        # other words
        ignored = [(p, c) for p, c in rows_calls if c.indifferent]
        rows_calls = [(p, c) for p, c in rows_calls if not c.indifferent]
    else:
        ignored = []
    if not rows_calls and undecided:
        p, c = undecided[0]
        nxt = _undecided_next(c, p, stated.kind)
        meta["mathema.policy"]["next"] = nxt
        return Probe(cj.name, statement, "unknown", n=len(undecided),
                     route="probe:counterfactual",
                     note=". ".join(t for t in (_undecided_reason(c, p, stated.kind), nxt)
                                    if t),
                     meta={**meta, "mathema.policy": {
                         **meta["mathema.policy"],
                         "reason": _undecided_reason(c, p, stated.kind)}})
    if not rows_calls and ignored:
        return unknown(_ignored_reason(stated, *ignored[0]))
    if not rows_calls:
        return unknown(_why_undecided(stated, params, current))
    calls = [c for _p, c in rows_calls]
    param = stated.parameter or (params[0] if len(params) == 1 else None)
    evidence = _confirmed(calls, current, floor, param)
    meta["mathema.policy"]["evidence"] = evidence
    wrong = next((c for p, c in rows_calls
                  if _behaviour_of(c) != stated.behaviour
                  or (stated.behaviour == "raises"
                      and not _raised_matches(c.raised, stated.exception))), None)
    if wrong is not None:
        p = next(pp for pp, c in rows_calls if c is wrong)
        did = _behaviour_of(wrong)
        cases = _cases([c for pp, c in rows_calls if pp == p], p, stated.kind,
                       stated.member)
        if cases is not None and len(cases) > 1 and all(c.premise for c in cases) \
                and len({c.member for c in cases}) == 1:
            reason = (f"stated; f {_split_words(cases, p)}")
            nxt = options([_state_clause(cases, "to state the two cases"),
                           "if not, change f"])
        else:
            reason = f"stated; f {did} instead: {_entry(wrong, p, stated.kind)}"
            nxt = options([f"if that is intended, state: "
                           f"{_stated_word(stated, did, wrong, calls)}", "if not, change f"])
        meta["mathema.policy"].update({"reason": reason, "next": nxt})
        return Probe(cj.name, statement, "falsified", n=len(calls), route="probe:counterfactual",
                     counterexample=_witness(wrong, p), note=f"{reason}\n{nxt}",
                     meta=meta)
    guard = None
    declined = ""
    for p in params:
        members = [stated.member] if stated.member else _members_of(fn, p, stated.kind)
        found_guards = [_guard_for(derived or {}, fn, p, stated.kind, m) for m in members]
        declined = declined or "".join(_not_taken(g) for g in found_guards[:1])
        if found_guards and all(g and g[0] == stated.behaviour
                                and _guard_raises_the_claimed(g, stated.exception, fn)
                                for g in found_guards) \
                and _guard_raised_it(fn, found_guards[0], calls):
            guard = found_guards[0]
    if guard is not None:
        reason = f"stated; from the guard on line {guard[2]}{_assuming(guard, meta)}; {evidence}"
        meta["mathema.policy"]["reason"] = reason
        return Probe(cj.name, statement, "proven", n=len(calls), route="examine",
                     note=reason, meta=meta)
    reason = f"stated{declined}; {evidence}"
    meta["mathema.policy"]["reason"] = reason
    return Probe(cj.name, statement, "holds", n=len(calls), route="probe:counterfactual",
                 note=reason, meta=meta)


def _split_words(cases: list, param: str) -> str:
    """What a member split by count does, in words: `drops a null slot
    when values remain and raises TypeError when every slot is null`."""
    member = cases[0].member
    what = f"a {member} slot" if member else "a missing slot"

    def did(case) -> str:
        return (f"raises {case.exception}" if case.behaviour == "raises" and case.exception
                else case.behaviour)
    parts = []
    for case in cases:
        when = ("when values remain" if case.premise.endswith(">= 1")
                else f"when every slot is {member or 'missing'}")
        parts.append(f"{did(case)} {when}")
    head = parts[0].split(" ", 1)
    first = f"{head[0]} {what} {head[1]}" if cases[0].behaviour == "drops" else parts[0]
    return " and ".join([first] + parts[1:])


def _premise_names_param(premise: str, param: str) -> bool:
    """Whether a premise reads the value of `param` itself, not only its
    count or length."""
    rest = re.sub(rf"\b(count|len)\(\s*{re.escape(param)}\b[^)]*\)", "", premise)
    return re.search(rf"\b{re.escape(param)}\b", rest) is not None


def _why_undecided(stated: Policy, params: list, current: "Batch | None") -> str:
    """Why no call decided a stated policy row: a premise that cannot be
    read at the missing point, or no call reaching it."""
    from ._missing_words import point_shown
    word = "None" if stated.kind == "absent" else (stated.member or "nan")
    for p in params:
        if stated.premise and _premise_names_param(stated.premise, p):
            return (f"the premise {stated.premise} cannot be decided at {p} = {word}; a "
                    f"policy row's premise is about the other parameters or about "
                    f"count(...)")
        reached = _relevant(current.calls if current else [], p, stated.kind,
                            stated.member, "")
        if stated.premise and reached:
            from ._linalg_eval import FUNCTIONS, as_array
            call = reached[0]
            env = {"len": len, **FUNCTIONS,
                   **{q: as_array(v) for q, v in call.point.items()}}
            from ._scan import dunder_name
            try:
                if dunder_name(stated.premise) is not None:
                    raise ValueError(stated.premise)
                eval(compile(stated.premise, "<premise>", "eval"),
                     {"__builtins__": {}}, env)
            except Exception:
                column = _hole_column(reached, p)
                if isinstance(call.point.get(p), dict) or column:
                    col = column or next(iter(call.point[p]), "c")
                    return (f"the premise {stated.premise} cannot be evaluated on a "
                            f"frame; name a column, count({p}.{col})")
                return (f"the premise {stated.premise} cannot be evaluated at "
                        f"{point_shown({p: call.point[p]})}")
            return (f"no call where {p} is missing met the premise {stated.premise}")
    who = stated.parameter or "a parameter"
    if _is_path(who):
        member = f" ({stated.member})" if stated.member else ""
        return (f"no call reached a {stated.kind} {who}{member}, so nothing says what f "
                f"does there; bind {who} in a claim that admits it")
    if stated.kind == "absent":
        return (f"no call reached {who} = None, so nothing says what f does there; bind "
                f"{who} in a claim that admits None")
    return (f"no call reached a missing {who}, so nothing says what f does there; bind "
            f"{who} in a claim that admits it")


def _ignored_reason(stated: Policy, p: str, call: Call) -> str:
    """Why a stated `drops`, `converts` or `introduces` row is undecided
    when every call that reached the hole left f indifferent to it: a
    value no fill of the slot changes cannot tell that word from f
    ignoring the slot."""
    from ._missing_words import value_shown
    hole = "None" if stated.kind == "absent" else "a missing value"
    return (f"every call that reached {hole} in {p} shows f ignores the hole: at "
            f"{_at(call, None)} it returns {value_shown(call.output)}, and no fill "
            f"of it changes that, so nothing tells {stated.behaviour} from "
            f"ignoring the slot; bind {p} in a claim where a value in that slot "
            f"changes what f returns")


def _adjudicate_return(cj, fn, stated, statement, current, meta, unknown):
    """`absent(f) introduces`: decided on the calls where f returned None
    from present inputs."""
    from .records import Probe
    from ._missing_words import declared_optional_return, point_shown
    calls = list(current.introduced) if current else []
    if not calls:
        return unknown("no call gave None back from present inputs, so nothing says "
                       "f introduces an absence")
    declared = declared_optional_return(fn)
    as_declared = (f", as its return type {declared} declares" if declared
                   else ", which its return type does not declare")
    reason = (f"stated; f returned None at {point_shown(calls[0].point)}, from present "
              f"inputs{as_declared}")
    meta["mathema.policy"].update({"reason": reason,
                                   "evidence": _confirmed(calls, current, False)})
    return Probe(cj.name, statement, "holds", n=len(calls), route="probe:counterfactual",
                 note=reason, meta=meta)


def _stated_word(policy: Policy, behaviour: str, call: Call,
                 calls: "list | None" = None) -> str:
    """The claim that states what `call` did, narrowed to the call's
    member when the other members behave otherwise."""
    member = policy.member
    if member is None and calls and policy.parameter:
        kind = policy.kind
        mine = _members_at(call, policy.parameter, kind)
        others = [c for c in calls
                  if not set(_members_at(c, policy.parameter, kind)) & set(mine)]
        if len(mine) == 1 and any(_behaviour_of(c) != behaviour for c in others):
            member = mine[0]
    word = replace(policy, member=member, behaviour=behaviour,
                   exception=call.raised if behaviour == "raises" else None)
    return policy_text(word)


def _is_path(name: "str | None") -> bool:
    from ._missing_policy import is_path
    return bool(name) and is_path(name)


def _admits(fn, param: str, kind: str) -> bool:
    from .domain import NO_ANNOTATION
    from .types import missing_policy_from_signature
    policy = missing_policy_from_signature(fn).get(param, NO_ANNOTATION)
    return bool(policy.absent) if kind == "absent" else bool(policy.members)


def _members_of(fn, param: str, kind: str) -> list:
    from .domain import NO_ANNOTATION
    from .types import missing_policy_from_signature
    if kind == "absent":
        return ["None"]
    policy = missing_policy_from_signature(fn).get(param, NO_ANNOTATION)
    return list(policy.members) or ["nan"]


def _guard_raised_it(fn, guard, calls) -> bool:
    """Intent:
        Whether a guard that raises raised every exception among the
        calls: each raising call, made again, raises from a `raise`
        statement in fn's own body (or fn's own entry guard), not from
        something fn did before reaching it. False only when a call made
        again raises the same exception from elsewhere; True for a guard
        that does not raise.
    """
    if guard is None or guard[0] != "raises":
        return True
    from .conjecture import _call_by_name, deliberate_raise
    for c in calls:
        if not c.raised:
            continue
        try:
            _call_by_name(fn, c.point)
        except Exception as exc:
            if type(exc).__name__ == c.raised and not deliberate_raise(exc, fn):
                return False
    return True


def _guard_for(guards: dict, fn, p: str, kind: str, member: "str | None"):
    """The guard that decides a parameter's kind (and member), or None."""
    if kind == "absent":
        return guards.get((p, "absent", "None")) or guards.get((p, "absent", None))
    found = guards.get((p, kind, member)) or guards.get((p, kind, None))
    if found is None and member in (None, "nan") \
            and set(_members_of(fn, p, kind)) <= {"nan"}:
        found = guards.get((p, kind, "nan"))
    return found


# --- what the body says ----------------------------------------------------

#: the methods that mark each hole of a container, read with `.any()`
_HOLE_MASKS = frozenset({"isna", "isnull", "is_null", "is_nan"})


def _any_hole_check(node, params) -> "str | None":
    """The parameter a test asks "holds a hole anywhere" of
    (`xs.isna().any()`, `xs.is_null().any()`, `xs.hasnans`), or None."""
    import ast
    if isinstance(node, ast.Attribute) and node.attr == "hasnans" \
            and isinstance(node.value, ast.Name) and node.value.id in params:
        return node.value.id
    if isinstance(node, ast.Call) and not node.args \
            and isinstance(node.func, ast.Attribute) and node.func.attr == "any":
        mask = node.func.value
        if isinstance(mask, ast.Call) and not mask.args \
                and isinstance(mask.func, ast.Attribute) \
                and mask.func.attr in _HOLE_MASKS \
                and isinstance(mask.func.value, ast.Name) \
                and mask.func.value.id in params:
            return mask.func.value.id
    return None


def _hole_kind(fn, param: str, kind: str, member: "str | None"):
    """Intent:
        The kind of the value a parameter holds at the hole a policy
        names: None for an absence, a float for `nan`, any object for
        anything else.
    """
    from ._raise_reading import ANY, ValueKind
    if kind == "absent":
        return ValueKind(frozenset({type(None)}))
    members = [member] if member else (_members_of(fn, param, kind) if fn else [])
    if members and set(members) <= {"nan"}:
        return ValueKind(frozenset({float}))
    return ANY


def _true_at_hole(test, param: str, kind: str, member: "str | None", fn=None) -> bool:  # :draft
    """Intent:
        Whether a guard's test is true when `param` holds the hole the
        policy names: `param is None` (or `== None`) at an absence,
        `param != param`, `isnan(param)` at `nan`, `isna(param)` or
        `isnull(param)` at either, or an `or` with such a part. A call
        counts only when its callee resolves, where `fn` is defined, to
        `math.isnan` or `numpy.isnan`, or to `pandas.isna` or
        `pandas.isnull`, whatever name it is called by.
    """
    import ast
    at_nan = kind == "missing" and member in (None, "nan")
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_true_at_hole(v, param, kind, member, fn) for v in test.values)
    if isinstance(test, ast.Compare) and len(test.ops) == 1 \
            and isinstance(test.left, ast.Name) and test.left.id == param:
        op, right = test.ops[0], test.comparators[0]
        if isinstance(op, (ast.Is, ast.Eq)) and isinstance(right, ast.Constant) \
                and right.value is None:
            return kind == "absent"
        if isinstance(op, ast.NotEq) and isinstance(right, ast.Name) and right.id == param:
            return at_nan
        return False
    if isinstance(test, ast.Call) and len(test.args) == 1 and not test.keywords \
            and isinstance(test.args[0], ast.Name) and test.args[0].id == param:
        if fn is None:
            return False
        import math
        import sys
        from ._raise_reading import _Namespace
        called = _Namespace(fn).resolve(test.func)
        numpy, pandas = sys.modules.get("numpy"), sys.modules.get("pandas")
        if called is math.isnan or (numpy is not None
                                    and called is getattr(numpy, "isnan", None)):
            return at_nan
        if pandas is not None and any(called is getattr(pandas, name, None)
                                      for name in ("isna", "isnull")):
            return kind == "absent" or at_nan
    return False


def _guard_raise(fn, facts, tree, node, raise_stmt, param: str, kind: str,
                 member: "str | None"):
    """Intent:
        The `ReadRaise` for a guard `node` whose body raises at
        `raise_stmt`, reached with `param` at the hole the policy names
        and the other parameters any value, or None when the path from
        the function's entry is not read as raising exactly one class
        there: the guard must be a statement of the function's own body
        whose test is true at the hole, every statement before it, its
        test and every statement before the raise must be unable to
        fail (`read_raise_path`), and an earlier guard that may be taken
        must itself raise a subclass of the class this one raises. None
        too when calling `fn` does not run that body: a wrapper whose call
        is not read, or a generator or coroutine function
        (`suspended_call_refusal`).

    Notes:
        The result is `(read, assumed)`. The path is read first with every
        other parameter any object. Where that does not read it, a
        parameter annotated `float`, `int`, `bool` or `str` is taken to
        hold a value of exactly that type (`_annotated_kind`), and
        `assumed` says so for each one the path names: "y is a float, as
        annotated".
    """
    from .symbolic._base import innermost, strip_docstring
    from ._raise_reading import ANY, ReadRaise, read_raise_path
    import ast
    if fn is None or not _true_at_hole(node.test, param, kind, member, innermost(fn)):
        return None
    from .symbolic._prove import suspended_call_refusal
    if suspended_call_refusal(fn) is not None:
        return None
    body_fn = innermost(fn)
    body = strip_docstring(tree.body)
    if not any(stmt is node for stmt in body):
        return None
    def read_with(kinds: dict):
        steps: list = []
        earlier: list = []
        for stmt in body:
            if stmt is node:
                break
            if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 \
                    and isinstance(stmt.body[0], ast.Raise):
                taken = read_raise_path(body_fn, steps + [("test", stmt.test)],
                                        stmt.body[0], kinds)
                if not isinstance(taken, ReadRaise):
                    return None, steps
                earlier.append(taken.cls)
                steps.append(("test", stmt.test))
                continue
            steps.append(("stmt", stmt))
        steps.append(("test", node.test))
        for stmt in node.body:
            if stmt is raise_stmt:
                break
            steps.append(("stmt", stmt))
        read = read_raise_path(body_fn, steps, raise_stmt, kinds)
        if not isinstance(read, ReadRaise) or not all(issubclass(c, read.cls) for c in earlier):
            return None, steps
        return read, steps

    kinds = {q: ANY for q in facts.params}
    kinds[param] = _hole_kind(fn, param, kind, member)
    read, _ = read_with(kinds)
    if read is not None:
        return read, ()
    every = {q: found for q in facts.params if q != param
             for found in [_annotated_kind(body_fn, q)] if found is not None}
    annotated = {q: found for q, found in every.items()
                 if _default_contradicts(body_fn, q, found[2]) is None}
    read, steps = read_with({**kinds, **{q: found[0] for q, found in annotated.items()}}) \
        if annotated else (None, [])
    if read is not None:
        named = {n.id for _, step in steps for n in ast.walk(step) if isinstance(n, ast.Name)}
        return read, tuple(f"{q} is {annotated[q][1]}, as annotated"
                           for q in facts.params if q in annotated and q in named)
    if len(every) == len(annotated):
        return None
    # the path is read only by taking an annotation its own default
    # contradicts: not read, and the row says which
    read, steps = read_with({**kinds, **{q: found[0] for q, found in every.items()}})
    if read is None:
        return None
    named = {n.id for _, step in steps for n in ast.walk(step) if isinstance(n, ast.Name)}
    return None, tuple(_default_contradicts(body_fn, q, every[q][2])
                       for q in facts.params
                       if q in every and q not in annotated and q in named)


#: the annotations a policy proof takes as a parameter's exact type, with
#: the words for each
_ANNOTATED_TYPES = ((float, "a float"), (int, "an int"), (bool, "a bool"), (str, "a string"))


def _annotated_kind(fn, param: str):  # :draft
    """Intent:
        `(kind, words, cls)` for a parameter annotated with exactly `float`,
        `int`, `bool` or `str`: a value of that one type, "a float", and
        the class.
        None for any other annotation or none. The annotation is the
        class itself, or its name as text where the function's module
        gives that name no other meaning.
    """
    from ._raise_reading import ValueKind
    try:
        annotation = fn.__annotations__.get(param)
    except AttributeError:
        return None
    for cls, words in _ANNOTATED_TYPES:
        if annotation is cls or (annotation == cls.__name__ and type(annotation) is str
                                 and cls.__name__ not in getattr(fn, "__globals__", {})):
            return ValueKind(frozenset({cls})), words, cls
    return None


def _default_contradicts(fn, param: str, cls: type) -> "str | None":  # :draft
    """Intent:
        Words for a parameter annotated `cls` whose default is not a value
        of exactly that type, so the signature itself contradicts taking
        the annotation as the type: "y is annotated float but its default
        None is not a float, so the annotation is not taken as its type".
        None for a parameter with no default or a default of that type.
    """
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    positional = code.co_varnames[:code.co_argcount]
    defaults = getattr(fn, "__defaults__", None) or ()
    held = dict(zip(positional[len(positional) - len(defaults):], defaults))
    held.update(getattr(fn, "__kwdefaults__", None) or {})
    if param not in held or type(held[param]) is cls:
        return None
    default = held[param]
    shown = repr(default) if default is None or type(default) in (int, float, bool, str) \
        else f"of type {type(default).__name__}"
    words = dict((c, w) for c, w in _ANNOTATED_TYPES)[cls]
    # :draft
    return (f"{param} is annotated {cls.__name__} but its default {shown} is not "
            f"{words}, so the annotation is not taken as its type")


def _not_taken(guard) -> str:  # :draft
    """Intent:
        The words for the annotations a guard's reading did not take as
        types because a default contradicts them, "; y is annotated float
        but ...", empty when there is none.
    """
    declined = guard[5] if guard is not None and len(guard) > 5 else ()
    return "".join(f"; {words}" for words in declined)


def guard_policies(facts, fn=None) -> dict:
    """Intent:
        The policy each guard in the body states, `{(param, kind, member):
        (behaviour, exception, line)}`, member None for the whole class:
        `if x is None: raise TypeError` states `absent(f, x)
        raises(TypeError)`, `if x != x: return 0.0` states `missing(f,
        x, nan) drops`. `x is None` covers absence only, `x != x` and
        `isnan(x)` the member `nan`, `isna(x)` every member and absence,
        `xs.isna().any()` (or `xs.hasnans`) every member in a container.
        A guard that returns `None` passes an absence on and turns a
        hole into an absence; one that returns `nan` (`float("nan")`,
        `math.nan`, `np.nan`) passes a hole on and turns an absence into
        a hole; one that returns the parameter itself passes it on; any
        other return drops. A raising check on each entry of a sequence
        parameter (`for v in xs: if isnan(v): raise`, `if any(isnan(v)
        for v in xs): raise`) states the policy for the holes in it.
        A raising guard's entry is `("raises", name, line, cls, assumed)`,
        `assumed` the annotations its reading took as types (`_guard_raise`): `cls`
        the class raised when the path from the entry of `fn` (the live
        function `facts` describes) to the `raise` is read as raising
        exactly that class (`_guard_raise`), else None, which marks the
        raise deliberate without proving it; with no `fn`, no raise is
        read.
    """
    import ast
    tree = getattr(facts, "tree", None)
    if tree is None:
        return {}
    params_here = set(facts.params)
    # `v` in `for v in xs` or `... for v in xs` names an entry of xs
    entries = {node.target.id: node.iter.id for node in ast.walk(tree)
               if isinstance(node, (ast.For, ast.comprehension))
               and isinstance(node.target, ast.Name)
               and isinstance(node.iter, ast.Name)
               and node.iter.id in params_here
               and node.target.id not in params_here}

    def entry_check(test) -> list:
        # a hole check on one entry name, alone or as `any(... for v in xs)`
        if isinstance(test, ast.Call) and getattr(test.func, "id", "") == "any" \
                and len(test.args) == 1 and isinstance(test.args[0], ast.GeneratorExp):
            test = test.args[0].elt
        if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) \
                and test.left.id in entries and len(test.ops) == 1 \
                and isinstance(test.ops[0], ast.NotEq) \
                and isinstance(test.comparators[0], ast.Name) \
                and test.comparators[0].id == test.left.id:
            return [(entries[test.left.id], "missing", "nan")]
        if isinstance(test, ast.Call) and len(test.args) == 1 \
                and isinstance(test.args[0], ast.Name) and test.args[0].id in entries:
            name = (test.func.attr if isinstance(test.func, ast.Attribute)
                    else getattr(test.func, "id", ""))
            if name == "isnan":
                return [(entries[test.args[0].id], "missing", "nan")]
            if name in ("isna", "isnull"):
                return [(entries[test.args[0].id], "missing", None)]
        return []
    params = set(facts.params)
    out: dict = {}

    def covered(test) -> list:
        # a test covers a parameter only when it depends on that parameter
        # alone: one check, or checks joined by `or`, each on one parameter
        parts = test.values if isinstance(test, ast.BoolOp) \
            and isinstance(test.op, ast.Or) else [test]
        keys: list = []
        for part in parts:
            found = checks(part)
            if not found:
                return []
            keys += found
        return keys

    def checks(test, compound: bool = False) -> list:
        keys: list = []
        if isinstance(test, ast.BoolOp) and not compound:
            return []
        for node in ast.walk(test):
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) \
                    and node.left.id in params and len(node.ops) == 1:
                op, right = node.ops[0], node.comparators[0]
                if isinstance(op, (ast.Is, ast.Eq)) and isinstance(right, ast.Constant) \
                        and right.value is None:
                    keys.append((node.left.id, "absent", "None"))
                if isinstance(op, ast.NotEq) and isinstance(right, ast.Name) \
                        and right.id == node.left.id:
                    keys.append((node.left.id, "missing", "nan"))
            hole_of = _any_hole_check(node, params)
            if hole_of is not None:
                # `xs.isna().any()`: a hole anywhere in the container
                keys.append((hole_of, "missing", None))
            if isinstance(node, ast.Call) and node.args \
                    and isinstance(node.args[0], ast.Name) and node.args[0].id in params:
                name = (node.func.attr if isinstance(node.func, ast.Attribute)
                        else getattr(node.func, "id", ""))
                if name == "isnan":
                    keys.append((node.args[0].id, "missing", "nan"))
                if name in ("isna", "isnull"):
                    keys += [(node.args[0].id, "missing", None),
                             (node.args[0].id, "absent", "None")]
        return keys

    def what(value, param) -> str:
        # what an expression is: None, a nan, the parameter itself, or a
        # value
        if value is None or (isinstance(value, ast.Constant) and value.value is None):
            return "None"
        if isinstance(value, ast.Name) and value.id == param:
            return "itself"
        if isinstance(value, ast.Name) and value.id == "nan":
            return "nan"
        if isinstance(value, ast.Attribute) and value.attr == "nan" \
                and isinstance(value.value, ast.Name) \
                and value.value.id in ("math", "np", "numpy"):
            return "nan"
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                and value.func.id == "float" and len(value.args) == 1 \
                and isinstance(value.args[0], ast.Constant) \
                and str(value.args[0].value).lower() == "nan":
            return "nan"
        return "value"

    def returned(body, param) -> "str | None":
        for stmt in body:
            if isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == param for t in stmt.targets):
                # the parameter replaced by a value: `if scale is None:
                # scale = 1.0`
                return what(stmt.value, param)
            if isinstance(stmt, ast.Return):
                return what(stmt.value, param)
        return None

    # a check that also reads something else decides only part of a
    # case, and a later guard for the same case sees only what is left
    shadowed: set = set()
    ifs = sorted((n for n in ast.walk(tree) if isinstance(n, ast.If)),
                 key=lambda n: (n.lineno, n.col_offset))
    for node in ifs:
        if isinstance(node.test, ast.UnaryOp):
            continue
        keys = [k for k in covered(node.test) if k not in shadowed]
        if not covered(node.test):
            shadowed.update(checks(node.test, compound=True))
        raise_stmt = next((s for s in node.body if isinstance(s, ast.Raise)), None)
        if not keys and raise_stmt is not None:
            keys = [k for k in entry_check(node.test) if k not in shadowed]
        if not keys:
            continue
        for p, kind, member in keys:
            back = returned(node.body, p)
            if raise_stmt is not None:
                # the class is kept only when the path from the
                # function's entry to the raise is read as raising
                # exactly that class; an unread guard still says the
                # raise is deliberate, and proves nothing
                found = _guard_raise(fn, facts, tree, node, raise_stmt, p, kind, member)
                declined: tuple = ()
                if found is not None and found[0] is None:
                    declined, found = found[1], None
                if found is not None:
                    read, assumed = found
                    out.setdefault((p, kind, member),
                                   ("raises", read.cls.__name__, node.lineno, read.cls,
                                    assumed))
                    continue
                exc = raise_stmt.exc
                name = None
                if isinstance(exc, ast.Call):
                    exc = exc.func
                if isinstance(exc, ast.Name):
                    name = exc.id
                elif isinstance(exc, ast.Attribute):
                    name = exc.attr
                out.setdefault((p, kind, member),
                               ("raises", name, node.lineno, None, (), declined))
            elif back is not None:
                if back == "itself":
                    # what came in goes back out
                    behaviour = "propagates"
                elif back == "value":
                    behaviour = "drops"
                elif back == "None":
                    behaviour = "propagates" if kind == "absent" else "converts"
                else:
                    behaviour = "propagates" if kind == "missing" else "converts"
                out.setdefault((p, kind, member), (behaviour, None, node.lineno))
    return out


# --- the rows a record carries for every parameter -------------------------

def _why_admitted(fn, param: str, kind: str, origin: str, word: str) -> str:
    """Why a kind reaches a parameter, as the row says it: `x is
    Optional[float], so f promised to take None`, `the claim lists nan
    for x`."""
    from .conjecture import _annotation_words
    if origin == "path":
        what = "a key left out" if word == "unset" else (
            "None" if kind == "absent" else word)
        return f"{param} may be {what}"
    if origin == "optional":
        return f"{param} is {_annotation_words(fn, param)}, so f promised to take None"
    if origin == "listed":
        return f"the claim lists {word} for {param}"
    return f"the claim admits {word} for {param}"


def _plain_type(fn, param: str) -> str:
    """A parameter's annotation without its `None`: `float` for
    `Optional[float]`."""
    from .conjecture import _annotation_words
    text = _annotation_words(fn, param) or "float"
    m = re.match(r"^Optional\[(.+)\]$", text)
    if m:
        return m.group(1)
    parts = [t.strip() for t in text.split("|") if t.strip() not in ("None", "NoneType")]
    return " | ".join(parts) or text


def _or(words: list) -> str:
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]


def _default_words(p: str, kind: str, member: "str | None", sig, container: bool,
                   short: bool = False) -> str:
    """What a default row is the default for: `default for a float,
    which may be nan`, `default for a list slot that may be null`,
    `default: x has no annotation, so it may be None`."""
    if kind == "absent":
        if sig.slot_type == "unannotated":
            return f"default: {p} has no annotation, so it may be None"
        return f"default for a {sig.slot_type}, which may be None"
    # a numeric slot holds no NaT; only a datetime one does
    members = [member] if member else ([m for m in sig.members
                                        if m != "NaT" or sig.slot_type == "datetime"]
                                       or ["nan"])
    if sig.slot_type == "unannotated":
        return f"default: {p} has no annotation, so it may be {_or(members)}"
    if container:
        return (f"mathema's default word for a {sig.slot_type} slot that may be "
                f"{_or(members)}, not a claim of yours" if short else
                f"default for a {sig.slot_type} slot that may be {_or(members)}")
    if short:
        return f"mathema's default word for a {sig.slot_type}, not a claim of yours"
    return f"default for a {sig.slot_type}, which may be {_or(members)}"


def _function_key(fn) -> str:
    from .authoring import _fn_key
    return _fn_key(fn)


def default_rows(fn, facts, domain: dict, covered: set, name_of,
                 optional_only: bool = False) -> list:
    """Intent:
        The policy rows a record carries for every parameter that admits
        a kind, beside the cases stated policy rows cover (`covered`, a
        set of `(kind, parameter, member, premise)`, parameter None for
        every parameter): a default for a kind the type alone admits
        (`missing(f, x) propagates` for a float, `absent(f, x) raises`
        for a parameter with no annotation), confirmed or contradicted by
        the calls; the observed behaviour for a kind the author admitted,
        where a raise stays unaccounted for until a claim states it; a
        derived row where a guard in the body or a library's own policy
        row states the behaviour; `absent(f) introduces` where the return
        type declares the None f gave back from present inputs. One row
        per member when the members behave differently or a stated row
        covers some of them. With `optional_only` (a record with no
        written claim), only the absence of a parameter an `Optional`
        annotation admits is judged, by calling f there.
    """
    from .domain import NO_ANNOTATION
    from .records import Probe
    from .types import missing_policy_from_signature
    current = active_batch()
    signature = missing_policy_from_signature(fn)
    guards = guard_policies(facts, fn)
    composed = composed_policies(fn, facts)
    rows = []
    for p in facts.params:
        sig = signature.get(p, NO_ANNOTATION)
        for kind in KINDS:
            origin = (current.origins.get((p, kind)) if current else None)
            admitted = (sig.absent if kind == "absent" else bool(sig.members)) \
                or origin is not None
            if not admitted:
                continue
            if optional_only and not (kind == "absent" and sig.annotated and sig.absent):
                continue
            mine = {(m, pr) for (k, q, m, pr) in covered if k == kind and q in (p, None)}
            if (None, "") in mine:
                continue
            stated_members = {m for m, pr in mine if m and not pr}
            premised = [(m, pr) for m, pr in mine if pr]
            if origin is None or origin == "type":
                origin = ("optional" if kind == "absent" and sig.annotated
                          and sig.absent else "type")
            done_members: set = set()
            guarded = any(k[0] == p and k[1] == kind for k in guards)
            # a library row composed through the body speaks for a kind
            # the type admits and no guard in the body decides; a kind the
            # author admitted stays observed (FM17)
            if p in composed and origin == "type" and not guarded \
                    and any(pol.kind == kind for pol in composed[p][1]):
                made = composed_rows(fn, facts, p, kind, composed[p][0],
                                     [pol for pol in composed[p][1]
                                      if (pol.member, pol.premise) not in mine
                                      and pol.member not in stated_members],
                                     name_of, stated=mine)
                rows += made
                done_members = {(r.meta or {}).get("mathema.policy", {}).get("member")
                                for r in made}
                if None in done_members:
                    continue
            def open_case(c, p=p, kind=kind, done_members=done_members,
                          stated_members=stated_members, premised=premised) -> bool:
                return not (set(_members_at(c, p, kind)) & (done_members | stated_members)) \
                    and not any((m is None or m in _members_at(c, p, kind))
                                and _in_region(pr, c) for m, pr in premised)
            calls = [c for c in _relevant(current.calls if current else [], p, kind,
                                          None, "") if open_case(c)]
            undecided = [c for c in _undecided_at(current, p, kind) if open_case(c)]
            if not calls and not mine and (
                    (kind == "absent" and sig.annotated and sig.absent)
                    or (not undecided and not optional_only
                        and current is not None
                        and (p, kind) in current.origins
                        and facts.param_kinds.get(p) != "table")):
                # what f does at a kind a parameter admits is judged
                # whatever the claims' draws found: for every Optional
                # parameter, and for every kind a claim's domain admits,
                # where no claim's draw reached it (a text parameter no
                # claim samples, a claim falsified at its first draw),
                # the row calls f there itself; a table's holes are
                # placed by the columns its claims bind, so a table is
                # left to them
                words = (["None"] if kind == "absent"
                         else list(sig.members or NO_ANNOTATION.members))
                calls, unread = _split_undecided(_run_floor(
                    fn, facts, _floor_points(fn, facts, p, kind, words, domain),
                    domain))
                undecided += unread
            if not calls and undecided:
                rows.append(_undecided_row(fn, p, kind, undecided, origin, name_of, Probe))
                continue
            # a record's own rows read the calls its claims made, and run
            # nothing of their own beyond that
            if not calls:
                continue
            rows += _member_rows(fn, p, kind, calls, origin, sig, guards, current,
                                 name_of, Probe,
                                 apart=bool(stated_members or premised) and kind == "missing")
    if optional_only:
        return rows
    rows += _path_rows(fn, covered, current, guards, name_of)
    rows += _return_rows(fn, covered, current, name_of)
    return rows


def _undecided_row(fn, p, kind, undecided: list, origin, name_of, Probe):
    """The row for `p` where every call at its missing value raised with
    the value present too: unknown, saying which arguments the raise
    stayed with."""
    call = undecided[0]
    policy = Policy(kind=kind, parameter=p)
    reason = _undecided_reason(call, p, kind)
    nxt = _undecided_next(call, p, kind)
    meta_policy = {"kind": kind, "parameter": p, "member": None, "premise": "",
                   "behaviour": None, "exception": None,
                   "source": "default" if origin == "type" else "observed",
                   "reason": reason, "sentence": reason}
    if nxt:
        meta_policy["next"] = nxt
    return Probe(name_of(policy), policy_text(policy), "unknown", n=len(undecided),
                 route="probe:counterfactual", note=". ".join(t for t in (reason, nxt) if t),
                 meta={"mathema.policy": meta_policy, "mathema.surface": "mathema"})


def _member_rows(fn, p, kind, calls, origin, sig, guards, current, name_of, Probe,
                 apart: bool = False) -> list:
    """One row for `calls` at `p`, or one per member when the members
    behave differently (or `apart` asks for one per member)."""
    by_member: dict = {}
    for c in calls:
        for m in _members_at(c, p, kind):
            by_member.setdefault(m, []).append(c)
    ways = {m: _decide(cs) for m, cs in by_member.items()}
    singles = {m: next(iter(w)) for m, w in ways.items() if len(w) == 1}
    split = (len(ways) > 1 and len(singles) == len(ways)
             and len(set(singles.values())) > 1)
    groups = ([(m, [c for c in by_member[m]
                    if _members_at(c, p, kind) == [m]] or by_member[m])
               for m in ways] if split or apart else [(None, calls)])
    return [_default_row(fn, p, kind, member, cs, origin, sig, guards, current,
                         name_of, Probe) for member, cs in groups]


#: what a path's row reads for the type of what it reaches: nothing is
#: known of a field's type here, so a kind it reaches is observed
_PATH_SIG = None


def _path_rows(fn, covered: set, current: "Batch | None", guards: dict, name_of) -> list:
    """Intent:
        The rows for every path (`o.note`, `d.note`, `o.lines[*].qty`) a
        call reached no value at, a field's or key's absence or a hole:
        observed, since a record's field is the language's or the
        claim's to admit, and a raise there unaccounted for until a
        claim states it. One row per member where the members behave
        differently; none for a case a stated row covers.
    """
    from ._missing_policy import is_path
    from .domain import MissingDefaults
    from .records import Probe
    calls = list(current.calls) if current else []
    targets: list = []
    for c in calls:
        for q, k, _m in _keys(c):
            if is_path(q) and (q, k) not in targets:
                targets.append((q, k))
    rows: list = []
    sig = MissingDefaults(False, (), "field", annotated=False)
    for path, kind in targets:
        mine = {(m, pr) for (k, q, m, pr) in covered if k == kind and q == path}
        if (None, "") in mine:
            continue
        stated_members = {m for m, pr in mine if m and not pr}
        found = [c for c in _relevant(calls, path, kind, None, "")
                 if not set(_members_at(c, path, kind)) & stated_members]
        if not found:
            continue
        rows += _member_rows(fn, path, kind, found, "path", sig, guards, current,
                             name_of, Probe, apart=bool(stated_members))
    return rows


def _return_rows(fn, covered: set, current: "Batch | None", name_of) -> list:
    """`absent(f) introduces`, proven from the return type where f gave
    None back from present inputs and the type declares the absence
    (`-> Optional[float]`). A None the type does not declare is no
    value: the value claims fail there, and no row is made for it."""
    from .records import Probe
    from ._missing_words import declared_optional_return, point_shown
    calls = list(current.introduced) if current else []
    declared = declared_optional_return(fn)
    if not calls or not declared or ("absent", None, None, "") in covered:
        return []
    policy = Policy(kind="absent", behaviour="introduces", source="annotation")
    reason = (f"from the return type {declared}: f returned None at "
              f"{point_shown(calls[0].point)} from present inputs; "
              f"{_confirmed(calls, current, False)}")
    meta = {"mathema.policy": {"kind": "absent", "parameter": None, "member": None,
                               "behaviour": "introduces", "exception": None,
                               "premise": "", "source": "annotation", "reason": reason},
            "mathema.surface": "mathema"}
    return [Probe(name_of(policy), policy_text(policy), "proven", n=len(calls),
                  route="examine", note=reason, meta=meta)]


def _default_row(fn, p, kind, member, calls, origin, sig, guards, current,
                 name_of, Probe):
    from ._missing_words import mixed_sentence, value_shown
    seen = _decide(calls)
    container = any(_in_slot(c, p, kind) for c in calls)
    guard = _guard_for(guards, fn, p, kind, member)
    policy = Policy(kind=kind, parameter=p, member=member)
    evidence = _confirmed(calls, current, False, p)
    meta_policy = {"kind": kind, "parameter": p, "member": member, "premise": "",
                   "evidence": evidence}
    meta = {"mathema.policy": meta_policy, "mathema.surface": "mathema"}
    key = _function_key(fn)

    def row(verdict, behaviour, exception, source, bracket, cx=None,
            route="probe:counterfactual", nxt=None, sentence=None, said=None,
            shown=None):
        stated = replace(policy, behaviour=behaviour, exception=exception, source=source)
        shown = shown or stated
        meta_policy.update({"behaviour": shown.behaviour, "exception": shown.exception,
                            "source": source, "reason": bracket})
        if nxt:
            meta_policy["next"] = nxt
        if sentence:
            meta_policy["sentence"] = sentence
        if said:
            meta_policy["said"] = said
        observed = observed_words(current, p, kind)
        if observed:
            meta_policy["observed"] = observed
        note = ". ".join(t for t in (sentence or bracket, said, observed, nxt) if t)
        return Probe(name_of(stated), policy_text(shown), verdict, n=len(calls),
                     route=route, counterexample=cx, note=note, meta=meta)

    if len(seen) > 1:
        members_seen = list(dict.fromkeys(m for c in calls
                                          for m in _members_at(c, p, kind)))
        ways = {m: {} for m in members_seen}
        raised: dict = {}
        for c in calls:
            ms = _members_at(c, p, kind)
            # a call indifferent to the slot is said as what it showed
            b = "indifferent" if c.indifferent else _behaviour_of(c)
            for m in ms:
                ways[m].setdefault(b, _at(c, None))
                if c.raised:
                    raised.setdefault(m, c.raised)
        noun = "slot" if container else None
        said = mixed_sentence(p, {m: w for m, w in ways.items() if w}, raised,
                              "container" if noun else None)
        cases = _cases(calls, p, kind, member, list(sig.members) or None)
        what = f"a missing {p}" if kind == "missing" else f"{p} = None"
        if cases:
            nxt = options([f"to make f treat {what} one way, change f",
                           _state_clause(cases, "to state each case")])
        elif kind == "missing" and container:
            nxt = (f"no premise on count({p}) or len({p}) tells these cases apart; make "
                   f"f treat {what} one way")
        else:
            nxt = (f"give each case a premise on another parameter that tells them apart, "
                   f"or make f treat {what} one way")
        return row("falsified", None, None, "observed",
                   f"f has no single policy for {what}",
                   sentence=f"f has no single policy for {what}", said=said, nxt=nxt,
                   cx=_witness(next(iter(seen.values())), p))
    (behaviour, call), = seen.items()
    exception = call.raised if behaviour == "raises" else None
    accepted = policy_text(replace(policy, behaviour=behaviour, exception=exception))
    if guard is not None and guard[0] == behaviour \
            and _guard_raised_it(fn, guard, calls):
        if not guard_is_read(guard):
            return row("holds", behaviour, exception, "derived",
                       # :draft
                       f"from the guard on line {guard[2]}, whose path to its raise "
                       f"is not read{_not_taken(guard)}; {evidence}")
        return row("proven", behaviour, exception, "derived",
                   f"from the guard on line {guard[2]}{_assuming(guard, meta)}; {evidence}",
                   route="examine")
    if origin == "type":
        from ._missing_words import DEFAULTS
        expected = DEFAULTS[kind]
        if behaviour == expected:
            words = _default_words(p, kind, member, sig, container)
            if kind == "absent" and sig.slot_type == "unannotated":
                bracket = (f"{words}, and f raises on it; {evidence}. Annotate {p} as "
                           f"float to exclude None; to write this row, run: mathema "
                           f"claims {key} --write")
            elif sig.slot_type == "unannotated":
                bracket = (f"{words}; {evidence}. Annotate {p} as float to say so; to "
                           f"write this row, run: mathema claims {key} --write")
            else:
                other = "raises or drops" if kind == "missing" else "drops or propagates"
                bracket = (f"{words}; {evidence}. Change the word to {other} if f "
                           f"should do otherwise; to keep it, run: mathema claims "
                           f"{key} --write")
            return row("holds", behaviour, None, "default", bracket)
        words = _default_words(p, kind, member, sig, container, short=True)
        bracket = f"{words}; f {behaviour} instead: {_entry(call, p, kind)}"
        out = value_shown(call.output)
        expected_policy = replace(policy, behaviour=expected, source="default")
        if call.indifferent:
            # f never read the hole: no fill of it changes the value
            bracket = (f"{words}; f ignores the hole instead: at {_at(call, None)} "
                       f"it returns {out}, and no fill of it changes that")
            nxt = (f"give the calls that ignore {p} a premise on another parameter "
                   f"that tells them apart, or make f treat a missing {p} one way")
            return row("falsified", expected, None, "default", bracket, nxt=nxt,
                       cx=_witness(call), shown=expected_policy)
        slot_member = member or (_members_in(call.point.get(p), kind) or ["nan"])[0]
        if behaviour == "drops":
            if kind == "absent":
                said = [f"if {out} is the answer f should give for {p} = None, state: "
                        f"{accepted}", "if not, make f raise"]
            elif container:
                said = [f"if {out} is the answer f should give when a slot is "
                        f"{slot_member}, state: {accepted}",
                        "if not, make f raise or give a hole back"]
            else:
                said = [f"if {out} is the answer f should give for a missing {p}, "
                        f"state: {accepted}", "if not, make f raise or give nan back"]
        elif behaviour == "raises":
            fix = (f"make f skip or fill the {slot_member} slot" if container
                   else "make f give nan back")
            said = [f"if the raise is intended, state: {accepted}", f"if not, {fix}"]
        elif behaviour == "propagates" and kind == "absent":
            said = [f"if giving None back is intended, state: {accepted}",
                    "if not, make f raise"]
        else:
            said = [f"if that is intended, state: {accepted}", "if not, change f"]
        nxt = options(said + [f"to accept it as a discovery, run: mathema accept {key} "
                              f"{name_of(expected_policy)} --as discovery --corrected "
                              f"\"{accepted}\""])
        return row("falsified", expected, None, "default", bracket, nxt=nxt,
                   cx=_witness(call), shown=expected_policy)
    held = _members_at(call, p, kind)
    word = (member or (held[0] if held else "None")) if origin == "path" else (
        "None" if kind == "absent" else (member or held[0] if held else "nan"))
    why = _why_admitted(fn, p, kind, origin, word)
    if behaviour == "raises":
        at = _at(call, p)
        if origin == "path":
            from ._missing_words import path_place
            place = path_place(p, (_members_at(call, p, kind) or ["null"])[0],
                               call.point, kind)
            sentence = (f"f raised {exception} at {place}, and no claim says it may")
            said = [f"if the raise is intended, state: {accepted}",
                    "if not, handle it in f",
                    f"to exclude it where {p} is bound, write: \\ {{{word}}}"]
            lead = ""
        elif origin == "optional":
            sentence = f"f raised {exception} at {at}, and no claim says it may"
            said = [f"if the raise is intended, state: {accepted}",
                    f"if not, handle None in f, or annotate {p} as {_plain_type(fn, p)}"]
            lead = f"{why}.\n"
        elif origin == "listed":
            sentence = (f"f raised {exception} at {at}, a point the claim lists, and no "
                        f"claim says it may")
            said = [f"if the raise is intended, state: {accepted}",
                    f"if not, handle {word} in f, or remove {word} from the set"]
            lead = ""
        else:
            sentence = (f"f raised {exception} at {at}, a value the claim admits, and "
                        f"no claim says it may")
            said = [f"if the raise is intended, state: {accepted}",
                    f"if not, handle {word} in f, or remove |{kind} from the domain"]
            lead = ""
        nxt = lead + options(said + [
            f"to accept the raise as a discovery, run: mathema accept {key} "
            f"{name_of(policy)} --as discovery --corrected \"{accepted}\""])
        return row("falsified", None, None, "observed", sentence, sentence=sentence,
                   nxt=nxt, cx=_witness(call, p))
    return row("holds", behaviour, None, "observed",
               f"observed: {why}; f {behaviour} it ({_entry(call, p, kind)}) "
               f"{_on_draws(calls, current)}")


def row_name(policy: Policy) -> str:
    """The name a policy row goes by, on the record and in a claims file:
    `missing[x]`, `missing[xs, null]`, `absent[x]`, `absent[f]` for the
    return, `missing[xs, count >= 1]` for a premised row."""
    parts = [policy.parameter or "f"]
    if policy.member:
        parts.append(policy.member)
    if policy.premise:
        premise = policy.premise
        if policy.parameter:
            premise = re.sub(rf"\bcount\(\s*{re.escape(policy.parameter)}\s*\)", "count",
                             premise)
        parts.append(premise)
    return f"{policy.kind}[{', '.join(parts)}]"


def contradicting_policies(statements: list) -> "str | None":
    """Intent:
        Why two of a function's policy claims cannot both hold, or None:
        the same kind, parameter, member and premise stated with two
        different behaviours (`missing(f, x) drops` beside `missing(f, x)
        propagates`).
    """
    seen: dict = {}
    for text in statements:
        stated = parse_policy(text if isinstance(text, str) else "")
        if stated is None or stated.behaviour is None:
            continue
        key = (stated.kind, stated.parameter, stated.member, stated.premise)
        other = seen.get(key)
        if other is not None and (other.behaviour != stated.behaviour or (
                other.exception and stated.exception
                and other.exception != stated.exception)):
            from ._missing_words import numbered
            return (numbered("two claims state two behaviours for one case",
                             [policy_text(other), policy_text(stated)])
                    + "\nKeep one (the record shows which f follows), or give each a "
                    "premise on another parameter or on count(...) that tells the "
                    "cases apart, "
                    + numbered("for example, one claim for each",
                               ["assuming count(xs) >= 1, ...",
                                "assuming count(xs) == 0, ..."]))
        seen.setdefault(key, stated)
    return None


# --- what a library's policy rows say, composed through the body ----------

_LIBRARY: dict = {}


def library_policies() -> dict:
    """`{library key: [Policy, ...]}` from the bundled compendium's policy
    rows (`numpy.mean: missing(f, a) propagates`), read once."""
    if _LIBRARY:
        return _LIBRARY
    import yaml

    from .compendium import _bundled_dir
    from .spec import claims_file_paths
    for path in claims_file_paths(_bundled_dir()):
        try:
            with open(path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        except Exception:
            continue
        for key, entry in data.items():
            if not isinstance(entry, dict):
                continue
            for row in entry.get("claims") or []:
                stated = parse_policy((row or {}).get("statement", ""))
                if stated is not None and stated.behaviour:
                    _LIBRARY.setdefault(key, []).append(stated)
    _LIBRARY.setdefault("", [])
    return _LIBRARY


#: method calls that read a sequence without changing it, allowed in the
#: test of a raising guard
_READING_METHODS = frozenset({"count", "isna", "isnull", "notna", "notnull",
                              "any", "all", "sum", "is_empty", "null_count"})
#: functions that read their argument without changing it
_READING_FUNCTIONS = frozenset({"len", "any", "all", "isnan", "isinstance"})


def _reads_only(test, param: str) -> bool:
    """Whether a guard's test only reads (names, constants, comparisons,
    `len(xs)`, `xs.count()`, `xs.empty`), never changing or binding
    anything."""
    import ast
    for n in ast.walk(test):
        if isinstance(n, ast.NamedExpr):
            return False
        if isinstance(n, ast.Call):
            func = n.func
            if isinstance(func, ast.Attribute) and func.attr in _READING_METHODS:
                continue
            if isinstance(func, ast.Name) and func.id in _READING_FUNCTIONS:
                continue
            if isinstance(func, ast.Attribute) and func.attr in _READING_FUNCTIONS:
                continue
            return False
    return True


def _raising_guard(stmt, param: str) -> bool:
    """Whether `stmt` is a guard that only refuses a call (`if
    xs.count() == 0: raise ...`): an `if` with no `else`, a test that
    only reads, and a body that only raises. The parameter reaches the
    rest of the body unchanged on every call it lets through."""
    import ast
    return (isinstance(stmt, ast.If) and not stmt.orelse
            and all(isinstance(b, ast.Raise) for b in stmt.body)
            and _reads_only(stmt.test, param))


def _touched_before_return(tree, ret, param: str) -> bool:
    """Whether a statement of the function other than the return `ret`
    reads or writes `param` (an in-place change, an alias, a branch
    that returns), a raising guard aside: a guard decides only the calls
    it refuses, and passes the others on unchanged."""
    import ast
    fdef = next((n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None)
    body = fdef.body if fdef is not None else []
    for stmt in body:
        if stmt is ret or (isinstance(stmt, ast.Expr)
                           and isinstance(stmt.value, ast.Constant)) \
                or _raising_guard(stmt, param):
            continue
        if any(isinstance(n, ast.Name) and n.id == param
               for n in ast.walk(stmt)):
            return True
    return False


def composed_policies(fn, facts) -> dict:
    """Intent:
        The policies a body inherits from the one library call it makes
        on a parameter, `{param: (key, [Policy, ...])}`: `return
        float(np.mean(xs))` inherits numpy.mean's rows, `return
        xs.mean()` on a `pandas.Series` pandas.Series.mean's, each
        restated over the parameter (`assuming count(xs) >= 1,
        missing(f, xs) drops`). A body that does anything else with the
        parameter (a statement before the return reading or changing
        it) inherits nothing.
    """
    import ast
    tree = getattr(facts, "tree", None)
    if tree is None:
        return {}
    returns = [n for n in ast.walk(tree) if isinstance(n, ast.Return) and n.value]
    if len(returns) != 1:
        return {}
    expr = returns[0].value
    while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) \
            and expr.func.id in ("float", "int") and len(expr.args) == 1:
        expr = expr.args[0]
    if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute):
        return {}
    if expr.keywords:
        # a library's rows state its call at the defaults; a call passing
        # anything more is a different call
        return {}
    rebound = {t.id for n in ast.walk(tree)
               for t in (n.targets if isinstance(n, ast.Assign)
                         else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign,
                                                             ast.For, ast.NamedExpr))
                         else [])
               if isinstance(t, ast.Name)}
    from .runtime_types import realised_parameters
    scope = getattr(fn, "__globals__", {}) or {}
    rows = library_policies()
    runtime = {p: d.adapter for p, d in realised_parameters(facts).items()}
    owner = expr.func.value
    key = param = None
    if isinstance(owner, ast.Name) and owner.id in runtime and not expr.args:
        param, key = owner.id, f"{runtime[owner.id]}.{expr.func.attr}"
    elif isinstance(owner, ast.Name) and len(expr.args) == 1 \
            and isinstance(expr.args[0], ast.Name) and expr.args[0].id in facts.params:
        module = getattr(scope.get(owner.id), "__name__", None)
        held = runtime.get(expr.args[0].id)
        # a library's rows speak for its own values: numpy's mean of a
        # pandas Series is pandas' reduction, which skips holes
        if module and (held is None or held.split(".")[0] == module.split(".")[0]):
            param, key = expr.args[0].id, f"{module}.{expr.func.attr}"
    if key is None or key not in rows or param in rebound \
            or _touched_before_return(tree, returns[0], param):
        # a parameter the body gives another value, changes in place or
        # binds to another name may reach the call changed, so the
        # call's rows do not speak for it
        return {}
    restated = []
    for policy in rows[key]:
        premise = re.sub(rf"\b{policy.parameter}\b", param, policy.premise) \
            if policy.parameter else policy.premise
        restated.append(replace(policy, parameter=param, premise=premise,
                                source="derived"))
    return {param: (key, restated)}


def body_is_the_library_call(facts, param: str, key: str) -> bool:
    """Intent:
        Whether the function's body is read as handing `param` to the
        one library call `key` (`math.sqrt`) on every path, so the
        library's own policy row for that argument is the function's.

    The reading, exactly: the function is a plain `def` with no
    decorator; its body, a docstring aside, is the single statement
    `return <call>`; `<call>` is `module.name(param)` with `param` its
    only argument and no keyword, or `param.name()` with no argument;
    and `module` is not itself a parameter. The one statement allowed
    before the return is `import module`, with no `as`, where `key` is
    `module.name`: it binds the name the call reads to that module and
    reads no parameter. Nothing else runs before the call, so no branch,
    raise or return can come first, and nothing is done with what the
    call gives back.

    Returns:
        True for that body. False for every other, a body that reaches
        the same call after a guard or another statement, or converts
        its result (`float(...)`), included.
    """
    import ast
    tree = getattr(facts, "tree", None)
    fdef = next((n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None) if tree is not None else None
    if not isinstance(fdef, ast.FunctionDef) or fdef.decorator_list:
        return False
    body = list(fdef.body)
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body or not isinstance(body[-1], ast.Return):
        return False
    call = body[-1].value
    if not isinstance(call, ast.Call) or call.keywords \
            or not isinstance(call.func, ast.Attribute) \
            or not isinstance(call.func.value, ast.Name):
        return False
    owner = call.func.value.id
    if not call.args:
        return len(body) == 1 and owner == param
    imports_owner = all(
        isinstance(stmt, ast.Import) and len(stmt.names) == 1
        and stmt.names[0].name == owner and stmt.names[0].asname is None
        and key == f"{owner}.{call.func.attr}" for stmt in body[:-1])
    return (imports_owner and len(call.args) == 1
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == param and owner not in facts.params)


def composed_rows(fn, facts, param: str, kind: str, key: str, policies: list,
                  name_of, stated: "set | None" = None) -> list:
    """The rows a parameter carries from a library's composed policy rows,
    each decided on the calls the check made: `proven` where the calls
    confirm it and the body is that one library call
    (`body_is_the_library_call`), `holds` where the calls confirm it and
    the body does anything more, `falsified` with the executed witness
    where they do not.
    A class row is decided on the members no stated row with the same
    premise covers (`stated`, a set of `(member, premise)`)."""
    from .records import Probe
    current = active_batch()
    rows = []
    for policy in policies:
        if policy.kind != kind:
            continue
        calls = _relevant(current.calls if current else [], param, kind,
                          policy.member, policy.premise)
        apart = sorted({m for m, pr in (stated or set())
                        if m and pr == policy.premise and policy.member is None})
        if apart:
            calls = [c for c in calls
                     if not set(_members_in(c.point.get(param), kind)) & set(apart)]
        if not calls:
            continue
        evidence = _confirmed(calls, current, False, param)
        if apart:
            shown = sorted({m for c in calls for m in _members_in(c.point.get(param), kind)})
            evidence = (evidence.replace("confirmed ", f"confirmed for {_and(shown)} ", 1)
                        + f"; {_and(apart)} {'is' if len(apart) == 1 else 'are'} stated "
                          f"separately")
        meta_policy = {"kind": kind, "parameter": param, "member": policy.member,
                       "behaviour": policy.behaviour, "exception": policy.exception,
                       "premise": policy.premise, "source": "derived",
                       "evidence": evidence}
        meta = {"mathema.policy": meta_policy, "mathema.surface": "mathema"}
        wrong = next((c for c in calls if _behaviour_of(c) != policy.behaviour
                      or (policy.behaviour == "raises"
                          and not _raised_matches(c.raised, policy.exception))), None)
        statement = policy_text(policy)
        if wrong is None:
            reason = f"from {key}'s own policy row, which f calls; {evidence}"
            read = body_is_the_library_call(facts, param, key)
            if not read:
                reason += ("; f does more than make that call, so "  # :draft
                           "a path no call took is not covered")  # :draft
            meta_policy["reason"] = reason
            rows.append(Probe(name_of(policy), statement,
                              "proven" if read else "holds", n=len(calls),
                              route="examine" if read else "probe:counterfactual",
                              note=reason, meta=meta))
            continue
        did = _behaviour_of(wrong)
        did_words = f"raises {wrong.raised}" if did == "raises" else did
        reason = (f"from {key}'s own policy row, which f calls; f {did_words} instead "
                  f"at {_at(wrong, param)}")
        cases = _cases(calls, param, kind, policy.member)
        if cases is not None and policy.premise:
            # the calls are the premise's, so each case keeps it
            cases = [c if c.premise else replace(c, premise=policy.premise)
                     for c in cases]
        if cases is not None and cases != [replace(policy, source="stated")] and \
                len(cases) > 1:
            nxt = options([_state_clause(cases, "if that is intended"), "if not, change f"])
        else:
            nxt = options([f"if that is intended, state: "
                           f"{_stated_word(policy, did, wrong, calls)}", "if not, change f"])
        meta_policy.update({"reason": reason, "next": nxt})
        rows.append(Probe(name_of(policy), statement, "falsified", n=len(calls),
                          route="probe:counterfactual", counterexample=_witness(wrong),
                          note=f"{reason}\n{nxt}", meta=meta))
    return rows


# --- the gates: is_missing_safe(f), is_absent_safe(f) --------------------

def _path_calls(fn, facts, params: list, kind: str, domain: dict,
                current: "Batch | None") -> dict:
    """`{path: [call, ...]}`: the calls where a path inside one of
    `params` reached no value of `kind`, and for absence a call per
    optional field of a record parameter no call reached, the field set
    to None."""
    from ._missing_policy import is_path, path_root
    out: dict = {}
    for c in (current.calls if current else []):
        for q, k, _m in _keys(c):
            if k == kind and is_path(q) and path_root(q) in params:
                if c not in out.setdefault(q, []):
                    out[q].append(c)
    if kind == "absent":
        for p in params:
            for path, point in _field_floor(fn, facts, p, domain):
                if path not in out:
                    found = _run_floor(fn, facts, [point])
                    if found:
                        out[path] = found
    for p in params:
        for keys, point in _type_floor(fn, facts, p, domain, kind):
            paths = [q for q, _k, _m in keys]
            if len(keys) == 1 and paths[0] in out:
                continue
            found = _run_floor(fn, facts, [point])
            for c in found:
                c.keys = list(keys)
            for q in paths:
                out.setdefault(q, []).extend(found)
    return out


def _annotation(fn, param: str):
    import typing
    try:
        return typing.get_type_hints(fn).get(param)
    except Exception:
        return None


def _admits_none(ann) -> bool:
    import types
    import typing
    return ann is type(None) or (
        typing.get_origin(ann) in (typing.Union, types.UnionType)
        and type(None) in typing.get_args(ann))


def _others(fn, facts, param: str, domain: dict) -> dict:
    """The parameters beside `param`, drawn inside their working domain."""
    import random

    from ._sampling import _RNG_SEED
    from .probing import _synth, signature_defaults
    rng = random.Random(_RNG_SEED)
    defaulted = signature_defaults(fn)
    return _past_guards(fn, facts, param, domain, {
        q: _synth(facts.param_kinds.get(q, "unknown"), rng, (domain or {}).get(q))
        for q in facts.params if q != param and q not in defaulted})


def _past_guards(fn, facts, param: str, domain: dict, drawn: dict) -> dict:
    """Intent:
        `drawn`, the parameters beside `param`, moved inside the
        function's working domain: where one of its own raising guards
        (`if not (0 <= y <= 1): raise ...`) would refuse the draw, each
        parameter is tried at a few values of its domain (the midpoint
        and finite ends, or 0, 1 and -1) until no guard refuses it; the
        draw as it was when none does. A guard on `param` itself is left
        to the row.
    """
    import itertools

    from . import _timeout as _timeout_mod
    from ._timeout import _with_timeout
    from .conjecture import _representative_values
    scalars = [q for q in drawn if isinstance(drawn[q], (int, float))
               and not isinstance(drawn[q], bool)]
    if not scalars or facts.tree is None or not facts.branch_count:
        return drawn

    def guards() -> list:
        from .symbolic._conditioned import lift_piecewise
        pw = lift_piecewise(fn, facts)
        return [cond for cond, _name in (pw.raise_guards if pw is not None else [])]
    try:
        found = _with_timeout(guards, _timeout_mod.FAST_TIMEOUT_SECONDS)
    except TimeoutError:
        return drawn
    except Exception:
        return drawn
    found = [c for c in found if all(str(sym) in drawn for sym in c.free_symbols)]
    if not found:
        return drawn

    def refused(point: dict) -> bool:
        for cond in found:
            try:
                if bool(cond.subs({sym: point[str(sym)] for sym in cond.free_symbols})):
                    return True
            except Exception:
                return True
        return False
    if not refused(drawn):
        return drawn
    choices = [[drawn[q], *_representative_values(facts.param_kinds.get(q, "scalar"),
                                                  (domain or {}).get(q))]
               for q in scalars]
    for values in itertools.islice(itertools.product(*choices), 64):
        point = {**drawn, **dict(zip(scalars, values))}
        if not refused(point):
            return point
    return drawn


_UNSET = object()


def _type_cases(cls, depth: int = 0, element: bool = False) -> list:
    """Intent:
        `[(steps, kind, member, leaf), ...]`: every place inside a value
        of record type `cls` (a dataclass, a pydantic model, a TypedDict)
        where its type states a no-value, with the value that puts it
        there: an Optional field or key holding None (`absent`, `null`),
        a TypedDict key its type does not require left out (`absent`,
        `unset`), a list element that is a float (`missing`, `nan`) or
        admits None (`missing`, `null`), and a float field of a record
        that is a list's element (`missing`, `nan`, `o.lines[*].qty`).
        `steps` walks from the value,
        `"*"` for a list's element; nested records are walked three
        levels deep.
    """
    import typing
    if depth > 3 or not _is_record_type(cls):
        return []
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        return []
    optional_keys = set(getattr(cls, "__optional_keys__", ())
                        if typing.is_typeddict(cls) else ())
    for name, ann in list(hints.items()):
        # a key's own Required/NotRequired marking, which typing reads
        # into the class itself only from Python 3.11
        word = str(typing.get_origin(ann)).rsplit(".", 1)[-1]
        if word in ("NotRequired", "Required") and typing.get_args(ann):
            hints[name] = typing.get_args(ann)[0]
            if word == "NotRequired":
                optional_keys.add(name)
            else:
                optional_keys.discard(name)
    out: list = []
    for name, ann in hints.items():
        if name in optional_keys:
            out.append(([name], "absent", "unset", _UNSET))
        inner = ann
        if _admits_none(ann):
            out.append(([name], "absent", "null", None))
            inner = next((a for a in typing.get_args(ann) if a is not type(None)), ann)
        if element and inner is float:
            out.append(([name], "missing", "nan", float("nan")))
        out += [([name, *steps], k, m, leaf) for steps, k, m, leaf in _inner_cases(inner, depth)]
    return out


def _inner_cases(ann, depth: int) -> list:
    """The cases inside a field's own type: a list's elements, a nested
    record's fields."""
    import typing
    if typing.get_origin(ann) is list and typing.get_args(ann):
        (element,) = typing.get_args(ann)[:1]
        out: list = []
        if element is float:
            out.append((["*"], "missing", "nan", float("nan")))
        inner = element
        if _admits_none(element):
            out.append((["*"], "missing", "null", None))
            inner = next((a for a in typing.get_args(element) if a is not type(None)),
                         element)
        out += [(["*", *steps], k, m, leaf) for steps, k, m, leaf
                in _type_cases(inner, depth + 1, element=True)]
        return out
    return _type_cases(ann, depth + 1)


def _is_record_type(cls) -> bool:
    import dataclasses
    import typing
    return isinstance(cls, type) and (dataclasses.is_dataclass(cls)
                                      or typing.is_typeddict(cls)
                                      or isinstance(getattr(cls, "model_fields", None),
                                                    dict))


def _set_at(value, steps: list, leaf):
    """A deep copy of `value` with `leaf` at `steps` (`_UNSET` leaves a
    key out); a list on the way holds one element, built if empty."""
    import copy
    out = copy.deepcopy(value)
    target = out
    for k, step in enumerate(steps):
        last = k == len(steps) - 1
        if step == "*":
            if not isinstance(target, list):
                return None
            if not target:
                return None
            if last:
                target[0] = leaf
            else:
                target = target[0]
            continue
        if isinstance(target, dict):
            if last:
                if leaf is _UNSET:
                    target.pop(step, None)
                else:
                    target[step] = leaf
            else:
                target = target.get(step)
        else:
            if last:
                object.__setattr__(target, step, leaf)
            else:
                target = getattr(target, step, None)
        if target is None and not last:
            return None
    return out


def _path_text(param: str, steps: list) -> str:
    return param + "".join("[*]" if s == "*" else f".{s}" for s in steps)


def _type_floor(fn, facts, param: str, domain: dict, kind: str) -> list:
    """Intent:
        `[(keys, point), ...]` for a record parameter: one point per place
        its type states a no-value of `kind`, the value there, and for
        absence one more with every Optional field of the record itself
        None together; the other parameters drawn inside their domains.
        `keys` are `(path, kind, member)` for the calls' filing.
    """
    cls = _annotation(fn, param)
    if not _is_record_type(cls):
        return []
    base = _plain_value(cls)
    if base is None:
        return []
    others = _others(fn, facts, param, domain)
    out: list = []
    top_null: list = []
    for steps, k, member, leaf in _type_cases(cls):
        if k != kind:
            continue
        made = _set_at(base, steps, leaf)
        if made is None:
            continue
        path = _path_text(param, steps)
        out.append(([(path, k, member)], {**others, param: made}))
        if len(steps) == 1 and member == "null" and k == "absent":
            top_null.append(steps)
    if len(top_null) > 1:
        made = base
        for steps in top_null:
            made = _set_at(made, steps, None)
        if made is not None:
            out.append(([(_path_text(param, st), "absent", "null") for st in top_null],
                        {**others, param: made}))
    return out

def _optional_fields(cls) -> list:
    """The fields of a record type (a pydantic model, a dataclass) whose
    annotation admits None."""
    import dataclasses
    import types
    import typing

    def admits_none(ann) -> bool:
        return ann is type(None) or (
            typing.get_origin(ann) in (typing.Union, types.UnionType)
            and type(None) in typing.get_args(ann))
    fields = getattr(cls, "model_fields", None)
    if isinstance(fields, dict):
        return [n for n, info in fields.items()
                if admits_none(getattr(info, "annotation", None))]
    if isinstance(cls, type) and dataclasses.is_dataclass(cls):
        try:
            hints = typing.get_type_hints(cls)
        except Exception:
            return []
        return [f.name for f in dataclasses.fields(cls) if admits_none(hints.get(f.name))]
    return []


def _plain_value(ann, depth: int = 0):
    """A present value of an annotation's type, for a record the floor
    builds: a record built field by field, `None` where nothing fits."""
    import types
    import typing
    origin = typing.get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in typing.get_args(ann) if a is not type(None)]
        return _plain_value(inner[0], depth) if inner else None
    simple = {str: "a", int: 1, float: 1.0, bool: True, list: [], dict: {}}
    if ann in simple:
        return simple[ann]
    if origin is list and typing.get_args(ann) and depth < 3:
        # one element, so a floor can put a no-value inside it
        element = _plain_value(typing.get_args(ann)[0], depth + 1)
        return [element] if element is not None else []
    if origin in (list, dict, tuple, set):
        return origin()
    if isinstance(ann, type) and typing.is_typeddict(ann) and depth < 3:
        try:
            hints = typing.get_type_hints(ann)
        except Exception:
            return None
        return {k: _plain_value(v, depth + 1) for k, v in hints.items()}
    if depth < 3:
        made = _plain_record(ann, depth + 1)
        if made is not None:
            return made
    return None


def _plain_record(cls, depth: int = 0):
    """An instance of a record type with a present value in every field
    its type does not default, or None for another type."""
    import dataclasses
    import typing
    fields = getattr(cls, "model_fields", None)
    try:
        if isinstance(fields, dict):
            values = {n: _plain_value(info.annotation, depth) for n, info in fields.items()
                      if info.is_required()}
            return cls.model_construct(**values)
        if isinstance(cls, type) and dataclasses.is_dataclass(cls):
            hints = typing.get_type_hints(cls)
            # a field its type defaults by a factory (an empty list) is built
            # too, so a floor can reach inside it
            values = {f.name: _plain_value(hints.get(f.name), depth)
                      for f in dataclasses.fields(cls)
                      if f.default is dataclasses.MISSING}
            return cls(**values)
    except Exception:
        return None
    return None


def _field_floor(fn, facts, param: str, domain: dict) -> list:
    """`[(path, point), ...]`: one point per optional field of a record
    parameter, that field set to None, the other parameters drawn
    inside their domains."""
    import dataclasses
    import random
    import typing

    from ._sampling import _RNG_SEED
    from .probing import _synth, signature_defaults
    try:
        cls = typing.get_type_hints(fn).get(param)
    except Exception:
        return []
    names = _optional_fields(cls)
    base = _plain_record(cls) if names else None
    if base is None:
        return []
    rng = random.Random(_RNG_SEED)
    defaulted = signature_defaults(fn)
    others = {q: _synth(facts.param_kinds.get(q, "unknown"), rng, (domain or {}).get(q))
              for q in facts.params if q != param and q not in defaulted}
    out = []
    for name in names:
        if hasattr(base, "model_copy"):
            value = base.model_copy(update={name: None})
        else:
            value = dataclasses.replace(base, **{name: None})
        out.append((f"{param}.{name}", {**others, param: value}))
    return out


def _stated_for(rows: list, kind: str, p: str, member: str) -> list:
    """The stated policy rows that speak for a parameter's member."""
    out = []
    for row in rows:
        pol = (row.meta or {}).get("mathema.policy") or {}
        if pol.get("kind") == kind and pol.get("parameter") in (p, None) \
                and pol.get("member") in (member, None):
            out.append(row)
    return out


def _library_for(composed: dict, p: str, kind: str, member: str) -> list:
    if p not in composed:
        return []
    return [pol for pol in composed[p][1]
            if pol.kind == kind and pol.member in (member, None)]


#: a behaviour word said of several members at once
_PLURAL = {"drops": "drop", "propagates": "propagate", "raises": "raise",
           "converts": "convert", "introduces": "introduce", "follows": "follow",
           "does": "do"}


def _plural(clause: str) -> str:
    """A clause whose subject is one member, said of several."""
    word, _, rest = clause.partition(" ")
    bare = word.rstrip(",;")
    return f"{_PLURAL.get(bare, bare)}{word[len(bare):]} {rest}".strip()


def _by_member(said: list) -> str:
    """Per-member clauses (`nan drops, ...`), members saying the same
    thing said once: `null and nan drop, stated`."""
    groups: dict = {}
    for clause in said:
        member, _, rest = clause.partition(" ")
        groups.setdefault(rest, []).append(member)
    out = []
    for rest, members in groups.items():
        out.append(f"{members[0]} {rest}" if len(members) == 1
                   else f"{_and(members)} {_plural(rest)}")
    return "; ".join(out)


def _library_words(policies: list, sep: str = " and ") -> str:
    """What premised library rows say, in words: `drops when values
    remain and propagates when every slot is missing`."""
    parts = []
    for pol in policies:
        word = (f"raises {pol.exception}" if pol.behaviour == "raises" and pol.exception
                else pol.behaviour)
        when = _when(pol.premise)
        parts.append(f"{word} {when}".strip())
    return sep.join(parts)


def _when(premise: str) -> str:
    """A count premise in words: `when values remain`, `when every slot
    is missing`."""
    if premise.endswith(">= 1"):
        return "when values remain"
    if premise.endswith("== 0"):
        return "when every slot is missing"
    return f"where {premise}" if premise else ""


def _follows(pol: Policy, call: Call) -> bool:
    return _behaviour_of(call) == pol.behaviour and (
        pol.behaviour != "raises" or _raised_matches(call.raised, pol.exception))


def _did(call: Call) -> str:
    """What one call did, as a verb phrase: `raises TypeError`, `drops`."""
    b = _behaviour_of(call)
    return f"raises {call.raised}" if b == "raises" else b


def _where(call: Call, p: str, member: str) -> str:
    """Where a call put the hole, in words: `when every slot is NA` for a
    container of that member alone, `at xs = [NA, 0.2]` otherwise."""
    from ._missing_words import _all_member, value_shown
    value = call.point.get(p)
    shown = value_shown(value)
    if _in_slot(call, p, "missing") and _all_member(shown, member):
        return f"when every slot is {member}"
    return f"at {_at(call, p)}"


#: verdicts from weakest to strongest, for a roll-up no stronger than
#: the weakest row it rests on
_VERDICT_STRENGTH = ("falsified", "unknown", "holds", "proven")


def _weaker(current: str, *verdicts: str) -> str:
    """The weakest of `current` and `verdicts` on `_VERDICT_STRENGTH`. A
    row's own falsification reaches the gate as a failure with its
    witness, so here it, and a verdict outside the scale (a skip),
    counts as unknown."""
    ranks = [_VERDICT_STRENGTH.index(v) if v in _VERDICT_STRENGTH[1:] else 1
             for v in (current, *verdicts)]
    return _VERDICT_STRENGTH[min(ranks)]


def _stronger(*verdicts: str) -> str:
    """The strongest of `verdicts` on `_VERDICT_STRENGTH`, a verdict
    outside the scale counting as unknown: the evidence for one premise
    is as strong as the strongest row that states it."""
    ranks = [_VERDICT_STRENGTH.index(v) if v in _VERDICT_STRENGTH[1:] else 1
             for v in verdicts]
    return _VERDICT_STRENGTH[max(ranks)]


def safety_gate(cj, fn, facts, domain: dict, stated_rows: list, guards: dict):
    """Intent:
        Adjudicate `is_missing_safe(f)` or `is_absent_safe(f)` (or one
        parameter's `is_absent_safe(x)`): every parameter that admits
        the kind has a policy the code follows at every member, reaching
        into a container's slots. `proven` when each member's policy is
        derived (a guard in the body, a library's own policy row where
        the body is that one library call) or stated and confirmed;
        `holds` when some member is confirmed by execution alone (a lone
        scalar called at every member, and a library's row the body
        reaches after doing anything else, included); `falsified` on a policy the code contradicts, a
        member treated more than one way, a raise no claim accounts for,
        or an absence f returns from present inputs that its return type
        does not declare. The absence gate also calls f at inputs with
        nothing missing, for the absence the result may carry. The row says, per parameter, what each member
        does and whose word it is; a falsified one also names its
        counterexample and the one next step, the same one the policy
        row gives.
    """
    import typing

    from ._missing_words import declared_optional_return, point_shown
    from .domain import NO_ANNOTATION
    from .records import Probe
    from .runtime_types import SEQUENCE_KINDS
    from .types import missing_policy_from_signature
    kind = "absent" if cj.relation == "is_absent_safe" else "missing"
    word = "absence" if kind == "absent" else "a missing value"
    whole = cj.lhs not in facts.params
    params = list(facts.params) if whole else [cj.lhs]
    statement = f"{cj.relation}({cj.lhs})"
    misspecified = none_default_misspecified(fn, params) if kind == "absent" else None
    if misspecified:
        return Probe(cj.name, statement, "skipped:misspecified", route=None,
                     note=misspecified, meta={"mathema.invalid_conjecture": True})
    current = active_batch()
    signature = missing_policy_from_signature(fn)
    composed = composed_policies(fn, facts)
    lone = len(facts.params) == 1
    parts: list = []
    table: dict = {}
    failures: list = []
    nexts: list = []
    weakest = "proven"
    witness = None
    n = 0
    for p in params:
        sig = signature.get(p, NO_ANNOTATION)
        origin = (current.origins.get((p, kind)) if current else None)
        admitted = (sig.absent if kind == "absent" else bool(sig.members)) \
            or origin is not None
        slot = sig.slot_type or "unannotated"
        if not admitted:
            parts.append(f"{p} ({slot}) admits no {'None' if kind == 'absent' else 'hole'}")
            continue
        if origin is None or origin == "type":
            origin = "optional" if kind == "absent" and sig.annotated and sig.absent \
                else "type"
        container = facts.param_kinds.get(p) in (*SEQUENCE_KINDS, "table")
        # a numeric slot holds no NaT; only a datetime one does
        members = [m for m in _members_of(fn, p, kind)
                   if m != "NaT" or slot == "datetime"]
        said: list = []
        library_follows: list = []
        library_breaks: list = []
        guarded = [m for m in members if _guard_for(guards, fn, p, kind, m)]
        for m in members:
            calls = _relevant(current.calls if current else [], p, kind, m, "")
            undecided = _undecided_at(current, p, kind, m)
            floor = False
            if not calls:
                calls, unread = _split_undecided(_run_floor(
                    fn, facts, _floor_points(fn, facts, p, kind, [m], domain, cj),
                    domain or {}))
                undecided += unread
                floor = bool(calls)
            n += len(calls)
            entry: dict = {"member": m}
            table.setdefault(p, []).append(entry)
            if not calls and undecided:
                entry["source"] = "unstated"
                said.append(f"{m} is undecided: {_undecided_reason(undecided[0], p, kind)}")
                weakest = "unknown" if weakest != "falsified" else weakest
                continue
            if not calls:
                entry["source"] = "unstated"
                said.append(f"{m} was never reached")
                weakest = "unknown" if weakest != "falsified" else weakest
                continue
            ways = _decide(calls)
            stated = _stated_for(stated_rows, kind, p, m)
            # a stated row falsified at this member (not only at another)
            wrong = []
            for r in stated:
                pol = parse_policy(r.statement) if r.verdict == "falsified" else None
                bad = [c for c in calls if pol is not None
                       and _in_region(pol.premise, c) and not _follows(pol, c)]
                if bad:
                    wrong.append((r, bad[0]))
            stated = [r for r in stated if r.verdict != "falsified"
                      or any(r is w for w, _c in wrong)]
            if wrong:
                w, bad_call = wrong[0]
                did = _did(bad_call)
                entry.update({"source": "stated", "behaviour": did.split(" ")[0]})
                said.append(f"{m} {did}, contradicting the stated `{w.statement}`")
                failures.append(f"{w.statement} is falsified: {w.counterexample}")
                witness = witness or w.counterexample
                nexts.append(((w.meta or {}).get("mathema.policy") or {}).get("next")
                             or "")
                continue
            premised = [r for r in stated if ((r.meta or {}).get("mathema.policy")
                                               or {}).get("premise")]
            guard_here = _guard_for(guards, fn, p, kind, m)
            if not _guard_raised_it(fn, guard_here, calls):
                guard_here = None
            library_here = [] if guard_here or origin != "type" else \
                _library_for(composed, p, kind, m)
            if stated and not premised and all(r.verdict == "unknown" for r in stated):
                # a stated row the calls did not decide leaves the member
                # undecided
                entry["source"] = "stated"
                said.append(f"{m}: {stated[0].statement} is undecided ({stated[0].note})")
                weakest = "unknown" if weakest != "falsified" else weakest
                continue
            if stated and not premised:
                behaviour, call = next(iter(ways.items()))
                entry.update({"source": "stated", "behaviour": behaviour})
                said.append(f"{m} {_did(call)}, stated")
                weakest = _weaker(weakest, *(r.verdict for r in stated))
                continue
            if premised or (library_here and any(pol.premise for pol in library_here)):
                stated_pols = [q for q in (parse_policy(r.statement) for r in premised)
                               if q is not None]
                rest = [pol for pol in library_here
                        if pol.premise not in {q.premise for q in stated_pols}]
                broken = next(((pol, c) for c in calls for pol in rest
                               if _in_region(pol.premise, c)
                               and not _follows(pol, c)), None)
                # a reading that left a premise's region is inconclusive
                # for that row, so it is no uncovered call either
                uncovered = [c for c in calls
                             if not any(_in_region(q.premise, c)
                                        or _left_region(q.premise, c)
                                        for q in stated_pols + rest)]
                if broken is not None:
                    pol, c = broken
                    entry.update({"source": "library", "behaviour": _behaviour_of(c)})
                    library_breaks.append((m, c, pol))
                    continue
                if uncovered:
                    c = uncovered[0]
                    entry.update({"source": "unstated", "behaviour": _behaviour_of(c)})
                    said.append(f"{m} {_did(c)} {_where(c, p, m)}, and no claim says "
                                f"it may")
                    failures.append(f"f {_did(c)} at {_at(c, p)}, and no claim says it may")
                    witness = witness or _witness(c)
                    continue
                if stated_pols:
                    entry["source"] = "stated"
                    # each premise is as strong as its strongest evidence,
                    # the stated row or the library's own row for it, and
                    # the member as weak as its weakest premise
                    read = bool(library_here) and body_is_the_library_call(
                        facts, p, composed[p][0])
                    library_level = "proven" if read else "holds"
                    for r, q in zip(premised, (parse_policy(r.statement)
                                               for r in premised)):
                        backed = q is not None and any(
                            pol.premise == q.premise
                            and all(_follows(pol, c) for c in calls
                                    if _in_region(pol.premise, c))
                            for pol in library_here)
                        weakest = _weaker(weakest, _stronger(
                            r.verdict, library_level)
                            if backed and r.verdict != "falsified" else r.verdict)
                    pieces = []
                    if rest:
                        pieces.append(f"{_library_words(rest)}, from "
                                      f"{composed[p][0]}'s own policy row")
                        if not read:
                            # the library's row for the premise no claim
                            # states was followed on the calls made, and
                            # the body is not read as that one call
                            pieces[-1] += ", confirmed at the points tried"  # :draft
                        weakest = _weaker(weakest, library_level)
                    pieces.append(f"{_library_words(stated_pols)}, stated")
                    said.append(f"{m} " + "; ".join(pieces))
                else:
                    entry["source"] = "library"
                    library_follows.append(m)
                continue
            as_member = m if kind == "missing" else None
            if len(ways) > 1:
                row = _default_row(fn, p, kind, as_member, calls, origin, sig, guards,
                                   current, row_name, Probe)
                cases = _cases(calls, p, kind, m)
                both = (_split_words(cases, p) if cases and len(cases) > 1
                        else _and([_did(c) + " " + _where(c, p, m)
                                   for c in ways.values()]))
                entry.update({"source": "unstated", "behaviours": {
                    b: _at(c, None) for b, c in ways.items()}})
                said.append(f"{m} {both}, and no claim states either")
                failures.append(f"f has no single policy for {p} = {m}")
                witness = witness or "\n".join(_witness(c) for c in ways.values())
                nexts.append(((row.meta or {}).get("mathema.policy") or {}).get("next")
                             or "")
                continue
            behaviour, call = next(iter(ways.items()))
            entry["behaviour"] = behaviour
            if behaviour == "raises":
                entry["exception"] = call.raised
            did = _did(call)
            guard = guard_here
            if guard is not None:
                entry["source"] = "guard"
                if guard[0] != behaviour:
                    said.append(f"{m} {did}, where the guard on line {guard[2]} says "
                                f"{guard[0]}")
                    failures.append(f"the guard on line {guard[2]} says {guard[0]} for "
                                    f"{p} = {m}, and f {behaviour}")
                    witness = witness or _witness(call)
                    continue
                said.append(f"{m} {did}, from the guard on line {guard[2]}")
                if not guard_is_read(guard) and weakest == "proven":
                    weakest = "holds"
                continue
            if library_here:
                if all(_follows(pol, c) for pol in library_here for c in calls):
                    entry["source"] = "library"
                    library_follows.append(m)
                else:
                    entry["source"] = "library"
                    bad = next(c for c in calls
                               if not all(_follows(pol, c) for pol in library_here))
                    library_breaks.append((m, bad, library_here[0]))
                continue
            default = behaviour == ("raises" if kind == "absent" else "propagates") \
                and origin == "type"
            if behaviour == "raises" and not default:
                row = _default_row(fn, p, kind, as_member, calls, origin, sig, guards,
                                   current, row_name, Probe)
                entry["source"] = "unstated"
                said.append(f"{m} raises {call.raised}, and no claim says it may")
                failures.append(f"f raised {call.raised} at {_at(call, p)}, and no claim "
                                f"says it may")
                witness = witness or _witness(call)
                nexts.append(((row.meta or {}).get("mathema.policy") or {}).get("next")
                             or "")
                continue
            exhaustive = lone and not container
            entry["source"] = "exhaustive" if exhaustive else (
                "default" if default else "observed")
            said.append(f"{m} {did}, {_confirmed(calls, current, floor or exhaustive, p)}"
                        f"; no claim states it yet")
            if weakest == "proven":
                # what the code did, with no claim saying it should
                weakest = "holds"
        clauses = []
        if library_follows:
            key = composed[p][0]
            words = _library_words(_library_for(composed, p, kind, library_follows[0]),
                                   sep=", ")
            clauses.append(f"{_and(library_follows)} follow"
                           f"{'s' if len(library_follows) == 1 else ''} {key}'s own "
                           f"policy row ({words})" if len(_library_for(
                               composed, p, kind, library_follows[0])) > 1 else
                           f"{_and(library_follows)} "
                           f"{words if len(library_follows) == 1 else _plural(words)}, "
                           f"from {key}'s own policy row")
            if not body_is_the_library_call(facts, p, key):
                # the row was followed on the calls made, and the body
                # is not read as that one call
                clauses[-1] += ", confirmed at the points tried"  # :draft
                if weakest == "proven":
                    weakest = "holds"
        for m, c, pol in library_breaks:
            key = composed[p][0]
            clauses.append(f"{m} does not: f {_did(c)} {_where(c, p, m)}"
                           if library_follows else
                           f"{m} does not follow {key}'s own policy row: f {_did(c)} "
                           f"{_where(c, p, m)}")
            failures.append(f"f does not follow {key}'s own policy row at {_at(c, p)}: "
                            f"f {_did(c).replace('raises', 'raised')} where the row says "
                            f"{pol.behaviour}")
            witness = witness or _witness(c)
            accepted = _cases([c], p, kind, m) or [replace(
                pol, member=m, behaviour=_behaviour_of(c),
                exception=c.raised if c.raised else None)]
            accepted = [replace(a, premise=a.premise or pol.premise) for a in accepted]
            verb = "the raise is" if c.raised else "that is"
            nexts.append(options([_state_clause(accepted, f"if {verb} intended"),
                                  "if not, change f"]))
        if said:
            clauses.append(_by_member(said))
        cover = ""
        if guarded and set(guarded) != set(members):
            cover = (f"; the guard covers {_and(guarded)}, not "
                     f"{_and([m for m in members if m not in guarded])}")
        parts.append(f"{p} ({slot}): {'; '.join(clauses)}{cover}")
        if guarded:
            for e in table.get(p, []):
                e["guarded"] = e["member"] in guarded
    # the fields and keys inside a parameter (R7): what a path reached
    # that is not a value, from the calls the check made and, for a
    # record's optional field no call reached, a floor of its own
    path_calls = _path_calls(fn, facts, params, kind, domain, current)
    for path, calls_here in path_calls.items():
        said = []
        by_member: dict = {}
        for c in calls_here:
            for m in _members_at(c, path, kind):
                by_member.setdefault(m, []).append(c)
        for m, calls in by_member.items():
            n += len(calls)
            entry = {"member": m}
            table.setdefault(path, []).append(entry)
            ways = _decide(calls)
            stated = [r for r in _stated_for(stated_rows, kind, path, m)
                      if ((r.meta or {}).get("mathema.policy") or {}).get("parameter")
                      == path]
            wrong = [r for r in stated if r.verdict == "falsified"]
            if wrong:
                w = wrong[0]
                entry.update({"source": "stated"})
                said.append(f"{m} contradicts the stated `{w.statement}`")
                failures.append(f"{w.statement} is falsified: {w.counterexample}")
                witness = witness or w.counterexample
                nexts.append(((w.meta or {}).get("mathema.policy") or {}).get("next") or "")
                continue
            if len(ways) > 1:
                entry["source"] = "unstated"
                said.append(f"{m} " + _and([_did(c) + " at " + _at(c, path)
                                            for c in ways.values()])
                            + ", and no claim states either")
                failures.append(f"f has no single policy for {path} ({m})")
                witness = witness or "\n".join(_witness(c, path) for c in ways.values())
                continue
            behaviour, call = next(iter(ways.items()))
            entry["behaviour"] = behaviour
            if stated:
                entry["source"] = "stated"
                said.append(f"{m} {_did(call)}, stated")
                weakest = _weaker(weakest, *(r.verdict for r in stated))
                continue
            if behaviour == "raises":
                row = _default_row(fn, path, kind, m, calls, "path", None, guards,
                                   current, row_name, Probe)
                entry.update({"source": "unstated", "exception": call.raised})
                said.append(f"{m} raises {call.raised}, and no claim says it may")
                failures.append(f"f raised {call.raised} at {_at(call, path)}, and no "
                                f"claim says it may")
                witness = witness or _witness(call, path)
                nexts.append(((row.meta or {}).get("mathema.policy") or {}).get("next")
                             or "")
                continue
            entry["source"] = "observed"
            said.append(f"{m} {_did(call)}, {_confirmed(calls, current, False, path)}; "
                        f"no claim states it yet")
            if weakest == "proven":
                weakest = "holds"
        if said:
            parts.append(f"{path} (field): {_by_member(said)}")
    from ._missing_policy import path_root
    for p in params:
        ann = _annotation(fn, p)
        if (ann is dict or typing.get_origin(ann) is dict) \
                and not any(path_root(q) == p for q in path_calls):
            parts.append(f"{p} is a plain dict, which states nothing about its keys, so "
                         f"the gate reaches a key only through a claim that binds it "
                         f"(`for {p}.key in ... | {{unset}}`)")
    if kind == "absent" and whole:
        # what the output may be: a None from present inputs is the
        # return type's to declare
        back = list(current.introduced) if current else []
        own = _present_calls(fn, facts, domain)
        n += len(own)
        back += [c for c in own if c.raised is None and c.output is None]
        if back:
            declared = declared_optional_return(fn)
            stated = [r for r in stated_rows
                      if ((r.meta or {}).get("mathema.policy") or {}).get("parameter") is None
                      and r.statement == "absent(f) introduces" and r.verdict != "falsified"]
            where = point_shown(back[0].point)
            if declared:
                parts.append(f"the result may be None, as the return type {declared} "
                             f"declares (f returned None at {where} from present inputs)")
            elif stated:
                parts.append(f"the result may be None, as stated (f returned None at "
                             f"{where} from present inputs)")
            else:
                import inspect
                try:
                    ann = inspect.signature(fn).return_annotation
                except (TypeError, ValueError):
                    ann = inspect.Signature.empty
                from ._annotation_text import annotation_text
                shown = ("no annotation" if ann is inspect.Signature.empty
                         else annotation_text(ann))
                sentence = (f"f returned None at {where} from present inputs, and its "
                            f"return type {shown} does not declare it")
                parts.append(sentence)
                failures.append(sentence)
                witness = witness or f"{where}: f returned None"
                nexts.append(f"declare the return type Optional[{shown}] if None is an "
                             f"answer f gives, or make f return a value there")
    sketch = "; ".join(parts) if parts else f"f has no parameter that admits {word}"
    meta = {"mathema.gate": {"kind": kind, "parameters": table}}
    nxt = next((x for x in nexts if x), "")
    if nxt:
        meta["mathema.gate"]["next"] = nxt
    if failures:
        meta["mathema.gate"]["reason"] = failures[0]
        return Probe(cj.name, statement, "falsified", n=n, route="probe:counterfactual",
                     counterexample=witness, note=sketch, sketch=sketch, meta=meta)
    if not table:
        return Probe(cj.name, statement, "proven", n=0, route="examine",
                     note=f"no parameter admits {word}; {sketch}", sketch=sketch,
                     meta=meta)
    if weakest == "unknown":
        return Probe(cj.name, statement, "unknown", n=n, route="probe:counterfactual",
                     note=sketch, sketch=sketch, meta=meta)
    return Probe(cj.name, statement, weakest, n=n,
                 route="examine" if weakest == "proven" else "probe:counterfactual",
                 note=sketch, sketch=sketch, meta=meta)
