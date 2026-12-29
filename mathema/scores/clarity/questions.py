# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The versioned question list, and posing it for one function.

`QUESTION_TYPES` lists every type of question with its aspect, its
scope (once for the function, or once per region) and its answers. A
type is posed once for the function, once per parameter, once per
effect family or once per call site.

`pose(fn)` reads only the signature and the source of `fn` (through
`inspect` and `ast`; `fn` is never called) and returns a `Posed`:

- the questions;
- the groups, each one question or several counted jointly, with the
  answer tuples that can occur together. Questions are joined into a
  group when an implication rule links them, and a group's allowed
  tuples are those every rule over its questions allows;
- the gates. The likeness of each parameter gates the questions that
  exist only under a likeness (`LIKENESS_QUESTIONS`, and
  `SOLO_LIKENESS_QUESTIONS` for a function of one parameter); the
  likeness of the result gates the
  bounds (`RESULT_LIKENESS_QUESTIONS`); the opening Effects question gates
  the effect families and determinism (`EFFECT_QUESTIONS`). A question
  that exists only under a pair of answers, the likeness of a
  parameter and the likeness of the result (`PAIR_QUESTIONS`: form,
  size), sits under a
  joint gate over both parents, weighted by the product of their
  posteriors. `rollup` gives the figure of the whole.

Two sets of rules decide the groups. `CHARACTER_RULES` and
`EFFECT_RULES` hold within one aspect and always apply. The
implication table passed to `pose` holds the rules across aspects; it
may be empty, and `RESULTS7_IMPLICATIONS` is the table measured on the
example functions. A rule that links a parameter's questions with the
function's own questions is applied to a function of one parameter
only, and a rule that ties a per-region question to a whole-function
one only when the function is posed as one region. Each rule not
applied is named in the result's notes with the reason.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import itertools
import math
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from mathema.scores.clarity.measure import (
    gated_rollup, total, weighted_children,
)
from mathema.scores.clarity.types import Figure, Gate, Group, Question, Rules

VERSION = "draft-1"
"""The version of the question list and of the posing rules."""

LIKENESSES = Rules().likenesses
"""The likenesses of a parameter or of a result: mathema's grouping
of values."""

POLICIES = ("propagates", "drops", "raises", "converts", "introduces",
            "mixed")
"""What a function does with a no-value input."""

YES_NO = ("yes", "no")

# Where a question is posed.
FUNCTION = "function"
PARAMETER = "parameter"
FAMILY = "family"
CALL = "call"

# Scopes, as `Question.scope` reads them.
WHOLE = "function"
REGION = "region"


@dataclass(frozen=True)
class QuestionType:
    """One type of question in the list.

    `stem` is the id of the type; a posed question's id is the stem,
    with the parameter, effect family or call site in brackets where
    the type is posed once per one of those. `per` says which.
    """

    stem: str
    aspect: str
    scope: str
    per: str
    answers: tuple[str, ...]
    text: str


QUESTION_TYPES: tuple[QuestionType, ...] = (
    # Domain
    QuestionType("domain.likeness", "domain", WHOLE, PARAMETER, LIKENESSES,
                 "Which likeness is the parameter's value?"),
    QuestionType("domain.missing", "domain", WHOLE, PARAMETER, POLICIES,
                 "What does the function do with a hole in the "
                 "parameter (a nan, a None element)?"),
    QuestionType("domain.absent", "domain", WHOLE, PARAMETER, POLICIES,
                 "What does the function do when the parameter is "
                 "None?"),
    QuestionType("domain.empty", "domain", WHOLE, PARAMETER,
                 ("safe", "not safe"),
                 "Does the function handle the parameter empty?"),
    QuestionType("domain.refuses", "domain", WHOLE, FUNCTION,
                 ("refuses some", "accepts all"),
                 "Does the function refuse some input of its declared "
                 "likeness?"),
    # Mapping
    QuestionType("mapping.result_likeness", "mapping", WHOLE, FUNCTION, LIKENESSES,
                 "Which likeness is the result's value?"),
    QuestionType("mapping.form", "mapping", REGION, PARAMETER,
                 ("constant", "straight line", "polynomial", "pieces",
                  "other"),
                 "What form does the result take in the parameter?"),
    QuestionType("mapping.bounded_below", "mapping", REGION, FUNCTION,
                 YES_NO, "Is the result bounded below?"),
    QuestionType("mapping.bounded_above", "mapping", REGION, FUNCTION,
                 YES_NO, "Is the result bounded above?"),
    QuestionType("mapping.no_value", "mapping", REGION, FUNCTION, YES_NO,
                 "Can the result be no value on an accepted input?"),
    QuestionType("mapping.pieces", "mapping", WHOLE, FUNCTION,
                 ("1", "2", "3 to 4", "5 or more"),
                 "How many pieces does the result have?"),
    QuestionType("mapping.size", "mapping", REGION, PARAMETER,
                 ("shorter", "longer", "same", "neither"),
                 "Is the result never longer than the parameter, never "
                 "shorter, always the same size, or neither?"),
    # Character
    QuestionType("character.direction", "character", WHOLE, PARAMETER,
                 ("up", "down", "both", "neither"),
                 "Is the result non-decreasing in the parameter, "
                 "non-increasing, both (constant), or neither?"),
    QuestionType("character.curvature", "character", WHOLE, PARAMETER,
                 ("convex", "concave", "both", "neither"),
                 "Is the result convex in the parameter, concave, both "
                 "(a straight line), or neither?"),
    QuestionType("character.mirrored", "character", WHOLE, PARAMETER,
                 ("even", "odd", "both", "neither"),
                 "Is the result even in the parameter, odd, both (zero), "
                 "or neither?"),
    QuestionType("character.applied_twice", "character", WHOLE,
                 PARAMETER, YES_NO,
                 "Does applying the function twice give what applying "
                 "it once gives?"),
    QuestionType("character.order", "character", WHOLE, FUNCTION,
                 ("does not matter", "matters"),
                 "Does the order of the inputs matter?"),
    QuestionType("character.scaling", "character", WHOLE, FUNCTION,
                 ("equivariant", "not equivariant"),
                 "Does scaling every input scale the result?"),
    QuestionType("character.list_order", "character", WHOLE, PARAMETER,
                 ("invariant", "not invariant"),
                 "Is the result the same for the parameter in any "
                 "order?"),
    QuestionType("character.shift", "character", WHOLE, PARAMETER,
                 ("equivariant", "not equivariant"),
                 "Does shifting every element of the parameter shift "
                 "the result by as much?"),
    # Effects
    QuestionType("effects.opening", "effects", WHOLE, FUNCTION,
                 ("nothing outside", "reads only", "writes"),
                 "Does the function touch anything outside its "
                 "arguments?"),
    QuestionType("effects.kind", "effects", WHOLE, FAMILY, YES_NO,
                 "Does the function touch this family of effects?"),
    QuestionType("effects.determinism", "effects", WHOLE, FUNCTION,
                 ("same result", "can differ"),
                 "Does the same call always give the same result?"),
    # Execution
    QuestionType("execution.accurate", "execution", WHOLE, FUNCTION,
                 ("stable", "not stable"),
                 "Is the result numerically accurate?"),
    QuestionType("execution.representable", "execution", WHOLE,
                 PARAMETER, ("safe", "not safe"),
                 "Is every value of the parameter carried without "
                 "overflow or loss?"),
    QuestionType("execution.recursion_ends", "execution", WHOLE,
                 FUNCTION, ("ends", "may not end"),
                 "Does the recursion end?"),
    # Dependencies
    QuestionType("dependencies.seam", "dependencies", WHOLE, CALL,
                 ("within contract", "outside contract"),
                 "Does this call meet what the callee accepts?"),
)

TYPES: Mapping[str, QuestionType] = {t.stem: t for t in QUESTION_TYPES}

EFFECT_FAMILIES = ("state", "env", "files", "net", "proc", "code", "msg")
"""The families of the effect vocabulary, one `effects.kind` question
each."""

LIKENESS_QUESTIONS: Mapping[str, tuple[str, ...]] = {
    "number": ("domain.missing", "character.direction",
               "character.curvature", "character.mirrored",
               "execution.representable"),
    "flag": (),
    "text": ("domain.empty",),
    "sequence": ("domain.missing", "domain.empty",
                 "character.list_order", "character.shift"),
    "mapping": ("domain.empty",),
    "other": (),
}
"""The per-parameter questions posed under each likeness of the
parameter."""

SOLO_LIKENESS_QUESTIONS: Mapping[str, tuple[str, ...]] = {
    "number": ("character.applied_twice",),
    "flag": (),
    "text": ("character.applied_twice",),
    "sequence": ("character.applied_twice",),
    "mapping": ("character.applied_twice",),
    "other": (),
}
"""The per-parameter questions posed under each likeness when the
function
has exactly one parameter."""

UNGATED_PARAMETER_QUESTIONS = ("domain.likeness", "domain.absent")
"""The per-parameter questions posed whatever the parameter's
likeness."""

FUNCTION_QUESTIONS = ("domain.refuses", "mapping.result_likeness",
                      "mapping.no_value", "mapping.pieces",
                      "execution.accurate")
"""The questions posed once for every function whatever any
likeness."""

RESULT_LIKENESS_QUESTIONS: Mapping[str, tuple[str, ...]] = {
    "number": ("mapping.bounded_below", "mapping.bounded_above"),
    "flag": (),
    "text": (),
    "sequence": (),
    "mapping": (),
    "other": (),
}
"""The function questions posed under each likeness of the
result."""

_SIZED = ("text", "sequence", "mapping")

PAIR_QUESTIONS: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("number", "number"): ("mapping.form",),
    **{(k, r): ("mapping.size",) for k in _SIZED for r in _SIZED},
}
"""The per-parameter questions posed under a pair of answers, the
likeness of the parameter and the likeness of the result; a pair not
listed poses
none."""

MANY_PARAMETER_QUESTIONS = ("character.order", "character.scaling")
"""The questions posed once for a function of two or more parameters."""

EFFECT_QUESTIONS: Mapping[str, tuple[str, ...]] = {
    "nothing outside": (),
    "reads only": ("effects.kind", "effects.determinism"),
    "writes": ("effects.kind", "effects.determinism"),
}
"""The questions posed under each answer of the opening Effects
question."""


# Rules


@dataclass(frozen=True)
class Implication:
    """A rule over the answers of several questions.

    `roles` are the stems of the questions it reads; `allows` takes
    their answers by stem and says whether they can occur together. A
    rule applies to a set of questions holding exactly one question of
    each role. `solo` marks a rule that holds only for a function of
    one parameter.
    """

    id: str
    roles: tuple[str, ...]
    allows: Callable[[Mapping[str, str]], bool] = field(compare=False)
    text: str
    solo: bool = False


def _imp(id_: str, roles: str, text: str,
         allows: Callable[[Mapping[str, str]], bool],
         solo: bool = False) -> Implication:
    stems = tuple(r if "." in r else _SHORT[r] for r in roles.split())
    return Implication(id_, stems, allows, text, solo)


_SHORT = {"F": "mapping.form", "P": "mapping.pieces",
          "D": "character.direction", "C": "character.curvature",
          "M": "character.mirrored", "I": "character.applied_twice",
          "BB": "mapping.bounded_below", "BA": "mapping.bounded_above",
          "MI": "domain.missing", "RF": "domain.refuses"}


def _a(a: Mapping[str, str], short: str) -> str:
    return a[_SHORT[short]]


CHARACTER_RULES: tuple[Implication, ...] = (
    _imp("C1", "M D C",
         "a function both even and odd in x is zero, so constant and "
         "straight in x",
         lambda a: _a(a, "M") != "both"
         or (_a(a, "D"), _a(a, "C")) == ("both", "both")),
    _imp("C2", "D C M",
         "a function constant in x is convex and concave in x, and even",
         lambda a: _a(a, "D") != "both"
         or (_a(a, "C") == "both" and _a(a, "M") in ("even", "both"))),
    _imp("C3", "D I",
         "a constant function applied twice gives the same constant",
         lambda a: _a(a, "D") != "both" or _a(a, "I") == "yes"),
    _imp("C4", "M D",
         "a function even and monotone in x is constant in x",
         lambda a: _a(a, "M") != "even"
         or _a(a, "D") in ("both", "neither")),
    _imp("C5", "C D M",
         "a function affine and not constant in x is not even in x",
         lambda a: not (_a(a, "C") == "both" and _a(a, "D") != "both"
                        and _a(a, "M") == "even")),
    _imp("C6", "C D",
         "a straight line in one variable that is not constant rises or "
         "falls",
         lambda a: not (_a(a, "C") == "both" and _a(a, "D") == "neither"),
         solo=True),
    _imp("C7", "C D M I",
         "a straight line that is not constant and gives the same "
         "result applied twice is the identity",
         lambda a: not (_a(a, "C") == "both" and _a(a, "D") != "both"
                        and _a(a, "I") == "yes")
         or (_a(a, "D"), _a(a, "M")) == ("up", "odd")),
    _imp("C8", "M C",
         "a function odd and convex (or concave) in x is affine in x",
         lambda a: _a(a, "M") != "odd" or _a(a, "C") in ("both", "neither")),
    _imp("C9", "D I",
         "a non-increasing function that gives the same result applied "
         "twice is constant",
         lambda a: not (_a(a, "D") == "down" and _a(a, "I") == "yes")),
)
"""The rules between direction, curvature, mirror and applied twice in
one parameter x, read for every value of the other parameters. With
one parameter they leave 33 of the 128 tuples."""

EFFECT_RULES: tuple[Implication, ...] = (
    Implication("E1", tuple(f"effects.kind.{f}" for f in EFFECT_FAMILIES),
                lambda a: any(v == "yes" for v in a.values()),
                "a function that touches something outside touches at "
                "least one family"),
)
"""The rules within the Effects aspect."""

_STRAIGHT = ("constant", "straight line")

RESULTS7_IMPLICATIONS: tuple[Implication, ...] = (
    _imp("R1", "D F",
         "direction in x is both exactly when the form in x is constant",
         lambda a: (_a(a, "D") == "both") == (_a(a, "F") == "constant")),
    _imp("R2", "C F",
         "curvature in x is both exactly when the form in x is constant "
         "or a straight line",
         lambda a: (_a(a, "C") == "both") == (_a(a, "F") in _STRAIGHT)),
    _imp("R3", "P F",
         "pieces is 1 exactly when no form is pieces",
         lambda a: (_a(a, "P") == "1") == (_a(a, "F") != "pieces")),
    _imp("R4", "F BB BA",
         "every form constant: bounded below and above",
         lambda a: _a(a, "F") != "constant"
         or (_a(a, "BB"), _a(a, "BA")) == ("yes", "yes")),
    _imp("R5", "F BB BA",
         "some form a straight line: bounded neither below nor above",
         lambda a: _a(a, "F") != "straight line"
         or (_a(a, "BB"), _a(a, "BA")) == ("no", "no")),
    _imp("R6", "F BB BA",
         "some form a polynomial: not bounded on both sides",
         lambda a: _a(a, "F") != "polynomial"
         or (_a(a, "BB"), _a(a, "BA")) != ("yes", "yes")),
    _imp("R7", "F C BB BA",
         "convex in x and not affine: not bounded above; concave and not "
         "affine: not bounded below",
         lambda a: _a(a, "F") in _STRAIGHT
         or not ((_a(a, "C") == "convex" and _a(a, "BA") == "yes")
                 or (_a(a, "C") == "concave" and _a(a, "BB") == "yes"))),
    _imp("R8", "F C D",
         "polynomial and convex or concave in x: direction in x is "
         "neither",
         lambda a: not (_a(a, "F") == "polynomial"
                        and _a(a, "C") in ("convex", "concave")
                        and _a(a, "D") != "neither")),
    _imp("R9", "F I",
         "one parameter, polynomial: applied twice does not give the "
         "same result",
         lambda a: _a(a, "F") != "polynomial" or _a(a, "I") == "no",
         solo=True),
    _imp("R10", "F D",
         "one parameter, straight line: direction is up or down",
         lambda a: _a(a, "F") != "straight line"
         or _a(a, "D") in ("up", "down"),
         solo=True),
    _imp("R11", "F M BB BA",
         "one parameter, polynomial and odd: unbounded on both sides; "
         "polynomial and even: bounded on exactly one side",
         lambda a: _a(a, "F") != "polynomial"
         or (_a(a, "M") != "odd"
             or (_a(a, "BB"), _a(a, "BA")) == ("no", "no"))
         and (_a(a, "M") != "even" or _a(a, "BB") != _a(a, "BA")),
         solo=True),
    _imp("R15", "MI RF",
         "missing policy raises: the function refuses some input of its "
         "declared likeness",
         lambda a: _a(a, "MI") != "raises"
         or _a(a, "RF") == "refuses some"),
)
"""The implications across questions measured on the example
functions, stated on the whole real line. No rule here links the
questions of two parameters, and none ties the likeness of the result to
whether it can be no value."""


def allowed_tuples(stems: Sequence[str],
                   rules: Iterable[Implication],
                   answers: Mapping[str, tuple[str, ...]] | None = None,
                   ) -> tuple[tuple[str, ...], ...]:
    """The answer tuples over `stems`, in product order, that every
    rule whose roles all lie in `stems` allows.

    `answers` gives the answer set of a stem not in `QUESTION_TYPES`.
    """
    sets = [(answers or {}).get(s) or TYPES[s].answers for s in stems]
    mine = [r for r in rules if set(r.roles) <= set(stems)]
    out = []
    for combo in itertools.product(*sets):
        view = dict(zip(stems, combo))
        if all(r.allows(view) for r in mine):
            out.append(combo)
    return tuple(out)


# The result


@dataclass(frozen=True)
class JointGate:
    """The groups posed only under a combination of answers of several
    parents.

    `children_by_answer` pairs one answer per parent, in `parents`
    order, with the ids of the groups posed under that combination. The
    parents' posteriors are independent, so a combination weighs the
    product of each parent's posterior at its answer.
    """

    parents: tuple[str, ...]
    children_by_answer: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]

    def children(self, answers: Sequence[str]) -> tuple[str, ...]:
        """The ids of the groups posed under one answer per parent."""
        for a, ids in self.children_by_answer:
            if a == tuple(answers):
                return ids
        return ()


@dataclass(frozen=True)
class Posed:
    """The questions posed for one function.

    `top` holds the ids of the groups posed whatever any parent
    answers, the parents among them. A group in `gates` is posed only
    under one answer of one parent, and a group in `joint_gates` only
    under a combination of answers of several. `stem_of` maps each
    question id to its type's stem. `source_read` is False when the
    source could not be read, so that only what the signature allows is
    posed; `notes` say what was left out and why.
    """

    version: str
    function: str
    parameters: tuple[str, ...]
    questions: tuple[Question, ...]
    groups: tuple[Group, ...]
    gates: tuple[Gate, ...]
    joint_gates: tuple[JointGate, ...]
    top: tuple[str, ...]
    stem_of: tuple[tuple[str, str], ...]
    source_read: bool
    notes: tuple[str, ...]

    def question(self, question_id: str) -> Question:
        """The question with this id."""
        for q in self.questions:
            if q.id == question_id:
                return q
        raise KeyError(question_id)

    def group(self, group_id: str) -> Group:
        """The group with this id."""
        for g in self.groups:
            if g.id == group_id:
                return g
        raise KeyError(group_id)

    def posed_under(self, assignment: Mapping[str, str]) -> tuple[str, ...]:
        """The ids of the groups posed under answers to some parents:
        the top groups, the children of every gate whose parent is
        assigned, and of every joint gate whose parents all are."""
        out = list(self.top)
        for g in self.gates:
            if g.parent in assignment:
                out += g.children((assignment[g.parent],))
        for jg in self.joint_gates:
            if all(q in assignment for q in jg.parents):
                out += jg.children([assignment[q] for q in jg.parents])
        return tuple(out)

    def group_of(self, question_id: str,
                 under: Mapping[str, str] | None = None) -> Group:
        """The group holding a question among those posed under the
        answers `under` gives to some parents."""
        for gid in self.posed_under(under or {}):
            g = self.group(gid)
            if question_id in g.question_ids:
                return g
        raise KeyError(question_id)


def rollup(posed: Posed, posteriors: Mapping[str, Sequence[float]],
           figures: Mapping[str, Figure]) -> Figure:
    """The figure of a posed function.

    `posteriors` gives P(k | E) for each parent over its answers, and
    `figures` the figure of every other group by id. The top groups
    add their figures; each gate adds its gated roll-up,

        log2 |A(K)| + sum_k P(k) posed(C_k),  H(P(K)) + sum_k P(k) open(C_k),

    and each joint gate over parents K1, ..., Km adds
    sum P(k1) ... P(km) figure(C_(k1, ..., km)), the parents' own bits
    being counted once, in their gates.
    """
    parents = {g.parent for g in posed.gates}
    whole = total(figures[g] for g in posed.top if g not in parents)
    for gate in posed.gates:
        parent = posed.group(gate.parent)
        kids = [total(figures[c] for c in gate.children(a))
                for a in parent.allowed]
        whole = whole + gated_rollup(posteriors[gate.parent], kids)
    for jg in posed.joint_gates:
        weights = [math.prod(posteriors[q][posed.group(q).index((a,))]
                             for q, a in zip(jg.parents, answers))
                   for answers, _ in jg.children_by_answer]
        kids = [total(figures[c] for c in ids)
                for _, ids in jg.children_by_answer]
        whole = whole + weighted_children(weights, kids)
    return whole


# Reading the function


def _qid(stem: str, where: str | None = None) -> str:
    return stem if where is None else f"{stem}[{where}]"


def _counted(param: inspect.Parameter) -> bool:
    return param.kind in (inspect.Parameter.POSITIONAL_ONLY,
                          inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          inspect.Parameter.KEYWORD_ONLY)


def _function_node(fn: Callable[..., object]
                   ) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | None:
    try:
        text = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    name = getattr(fn, "__name__", "")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            return node
    lambdas = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)]
    if name == "<lambda>" and len(lambdas) == 1:
        return lambdas[0]
    return None


def _local_names(node: ast.AST) -> frozenset[str]:
    args = node.args  # type: ignore[attr-defined]
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    names |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
    declared: set[str] = set()
    body = node.body if isinstance(node.body, list) else [node.body]  # type: ignore[attr-defined]
    for stmt in body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                names.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef)):
                names.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                names |= {(a.asname or a.name).split(".")[0]
                          for a in n.names}
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                declared |= set(n.names)
            elif isinstance(n, ast.arg):
                names.add(n.arg)
    return frozenset(names - declared)


def _scope(fn: Callable[..., object]) -> dict[str, object]:
    try:
        cv = inspect.getclosurevars(fn)
    except (TypeError, ValueError):
        return {}
    out: dict[str, object] = dict(vars(builtins))
    out.update(cv.builtins)
    out.update(getattr(fn, "__globals__", {}))
    out.update(cv.nonlocals)
    return out


def _resolve(expr: ast.expr, scope: Mapping[str, object],
             local: frozenset[str]) -> object | None:
    chain: list[str] = []
    while isinstance(expr, ast.Attribute):
        chain.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name) or expr.id in local \
            or expr.id not in scope:
        return None
    obj = scope[expr.id]
    for attr in reversed(chain):
        try:
            obj = inspect.getattr_static(obj, attr)
        except AttributeError:
            return None
        if isinstance(obj, (staticmethod, classmethod)):
            obj = obj.__func__
    return obj


def _same(a: object, b: object) -> bool:
    try:
        return a is b or inspect.unwrap(a) is inspect.unwrap(b)  # type: ignore[arg-type]
    except ValueError:
        return a is b


@dataclass(frozen=True)
class _Calls:
    seams: tuple[str, ...]
    recursive: bool


def _body_nodes(node: ast.AST) -> list[ast.AST]:
    """Every node of the body of a def or lambda: what runs when the
    function is called. Its decorators, argument defaults and
    annotations run once, when the function is defined, and are not
    part of it."""
    body = node.body if isinstance(node.body, list) else [node.body]  # type: ignore[attr-defined]
    return [n for stmt in body for n in ast.walk(stmt)]


def _calls(fn: Callable[..., object], node: ast.AST) -> _Calls:
    scope = _scope(fn)
    local = _local_names(node)
    sites = sorted((n for n in _body_nodes(node) if isinstance(n, ast.Call)),
                   key=lambda n: (n.lineno, n.col_offset,
                                  n.end_lineno or 0, n.end_col_offset or 0))
    seen: dict[str, int] = {}
    seams = []
    recursive = False
    for call in sites:
        callee = _resolve(call.func, scope, local)
        if callee is None:
            continue
        if _same(callee, fn):
            recursive = True
            continue
        if not inspect.isfunction(callee):
            continue
        name = f"{callee.__module__}.{callee.__qualname__}"
        k = seen.get(name, 0)
        seen[name] = k + 1
        seams.append(f"{name}#{k}")
    return _Calls(tuple(seams), recursive)


# Posing


RESULT = "mapping.result_likeness"
OPENING = "effects.opening"


def _question(stem: str, where: str | None = None) -> Question:
    t = TYPES[stem]
    return Question(_qid(stem, where), t.aspect, t.scope, t.answers)


@dataclass(frozen=True)
class _Slot:
    question: Question
    stem: str


def _slots(stems: Iterable[str], where: str | None) -> list[_Slot]:
    out = []
    for s in stems:
        if s == "effects.kind":
            out += [_Slot(Question(f"effects.kind[{f}]", "effects", WHOLE,
                                   YES_NO), f"effects.kind.{f}")
                    for f in EFFECT_FAMILIES]
        else:
            out.append(_Slot(_question(s, where), s))
    return out


def _type_of(stem: str) -> QuestionType:
    if stem.startswith("effects.kind."):
        return TYPES["effects.kind"]
    return TYPES[stem]


def _mixes_parameters(rule: Implication) -> bool:
    return len({_type_of(s).per == PARAMETER for s in rule.roles}) > 1


def _mixes_scopes(rule: Implication) -> bool:
    return len({_type_of(s).scope for s in rule.roles}) > 1


@dataclass(frozen=True)
class _Context:
    solo: bool
    single_region: bool


def _binding(rule: Implication, slots: Sequence[_Slot],
             ctx: _Context) -> list[int] | None:
    if rule.solo and not ctx.solo:
        return None
    if _mixes_parameters(rule) and not ctx.solo:
        return None
    if _mixes_scopes(rule) and not ctx.single_region:
        return None
    at = []
    for role in rule.roles:
        hits = [i for i, s in enumerate(slots) if s.stem == role]
        if len(hits) != 1:
            return None
        at.append(hits[0])
    return at


def _components(slots: Sequence[_Slot], rules: Sequence[Implication],
                ctx: _Context
                ) -> list[tuple[list[int], list[Implication]]]:
    parent = list(range(len(slots)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    used: list[tuple[Implication, list[int]]] = []
    for rule in rules:
        at = _binding(rule, slots, ctx)
        if at is None:
            continue
        used.append((rule, at))
        for i in at[1:]:
            parent[find(i)] = find(at[0])
    roots: dict[int, list[int]] = {}
    for i in range(len(slots)):
        roots.setdefault(find(i), []).append(i)
    out = []
    for members in roots.values():
        mine = [r for r, at in used if find(at[0]) == find(members[0])]
        out.append((members, mine))
    return out


def _group(slots: Sequence[_Slot], members: Sequence[int],
           rules: Sequence[Implication]) -> Group:
    qs = [slots[i].question for i in members]
    if len(qs) == 1 and not rules:
        q = qs[0]
        return Group(q.id, (q.id,), tuple((a,) for a in q.answers))
    stems = [slots[i].stem for i in members]
    answers = {slots[i].stem: slots[i].question.answers for i in members}
    allowed = allowed_tuples(stems, rules, answers)
    ids = tuple(q.id for q in qs)
    return Group("+".join(ids), ids, allowed)


def _order(slots: list[_Slot]) -> list[_Slot]:
    rank = {t.stem: i for i, t in enumerate(QUESTION_TYPES)}
    return sorted(slots, key=lambda s: rank[_type_of(s.stem).stem])


@dataclass
class _Cond:
    """A question posed under some combinations of answers of its
    parents."""

    slot: _Slot
    parents: tuple[str, ...]
    combos: set[tuple[str, ...]]


def _not_applied(rule: Implication, ctx: _Context, n: int) -> str:
    if rule.solo and not ctx.solo:
        return "holds for a function of one parameter only"
    if _mixes_parameters(rule) and not ctx.solo:
        return (f"links a parameter's questions with the function's "
                f"own, and the function has {n} parameters")
    if _mixes_scopes(rule) and not ctx.single_region:
        return ("ties a per-region question to a whole-function one, "
                "and the function is not posed as one region")
    return "its questions are never posed together"


def pose(fn: Callable[..., object],
         implications: Sequence[Implication] = (),
         single_region: bool = True) -> Posed:
    """The questions, groups and gates of `fn`, from its signature and
    source alone; `fn` is never called.

    `implications` is the table of rules across aspects (empty by
    default; `RESULTS7_IMPLICATIONS` is the measured table). The rules
    within an aspect always apply. `single_region` says the function is
    posed as one region; when False, a rule tying a per-region question
    to a whole-function one is not applied. Annotations do not change
    what is posed: a declared likeness is evidence about the likeness
    question.
    """
    notes: list[str] = []
    name = getattr(fn, "__qualname__", None) or repr(fn)
    module = getattr(fn, "__module__", None)
    function = f"{module}.{name}" if module else name
    try:
        sig_params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        sig_params = []
        notes.append("signature not readable: no parameter questions "
                     "posed")
    params = [p.name for p in sig_params if _counted(p)]
    variadic = [p.name for p in sig_params if not _counted(p)]
    if variadic:
        notes.append("variadic parameters not posed: "
                     + ", ".join(variadic))
    ctx = _Context(solo=len(params) == 1 and not variadic,
                   single_region=single_region)

    node = _function_node(fn)
    source_read = node is not None
    calls = _calls(fn, node) if node is not None else _Calls((), False)
    if not source_read:
        notes.append("source not readable: dependencies and recursion "
                     "not posed")

    rules = list(CHARACTER_RULES) + list(EFFECT_RULES) + list(implications)
    if not ctx.solo and params:
        apart = sorted({r.id for r in implications
                        if _mixes_parameters(r)})
        if apart:
            notes.append("rules linking a parameter's questions with the "
                         "function's apply to one parameter only, not "
                         "applied: " + ", ".join(apart))

    # The questions posed whatever any parent answers, the parents
    # among them.
    pool: list[_Slot] = []
    for p in params:
        pool += _slots(UNGATED_PARAMETER_QUESTIONS, p)
    pool += _slots(FUNCTION_QUESTIONS, None)
    if len(params) >= 2:
        pool += _slots(MANY_PARAMETER_QUESTIONS, None)
    pool += _slots((OPENING,), None)
    if calls.recursive:
        pool += _slots(("execution.recursion_ends",), None)
    pool += [_Slot(_question("dependencies.seam", s), "dependencies.seam")
             for s in calls.seams]
    likeness_of = {p: _qid("domain.likeness", p) for p in params}
    parent_ids = [likeness_of[p] for p in params] + [RESULT, OPENING]
    answers_of = {q: LIKENESSES for q in parent_ids}
    answers_of[OPENING] = TYPES[OPENING].answers
    free = [s for s in pool if s.question.id not in parent_ids]

    # The questions posed under answers of parents, by block: one block
    # per parameter, one for the likeness of result, one for effects.
    conds: dict[str, _Cond] = {}
    block_of: dict[str, str] = {}

    def cond(slots: list[_Slot], parents: tuple[str, ...],
             combo: tuple[str, ...], block: str) -> None:
        for s in slots:
            c = conds.setdefault(s.question.id, _Cond(s, parents, set()))
            if c.parents != parents:
                raise AssertionError(f"{s.question.id!r} is posed under "
                                     f"two sets of parents")
            c.combos.add(combo)
            block_of[s.question.id] = block

    for p in params:
        for k in LIKENESSES:
            stems = LIKENESS_QUESTIONS[k] + (SOLO_LIKENESS_QUESTIONS[k]
                                         if ctx.solo else ())
            cond(_slots(stems, p), (likeness_of[p],), (k,), p)
        for (k, r), stems in PAIR_QUESTIONS.items():
            cond(_slots(stems, p), (likeness_of[p], RESULT), (k, r), p)
    for r in LIKENESSES:
        cond(_slots(RESULT_LIKENESS_QUESTIONS[r], None), (RESULT,), (r,),
             RESULT)
    for a, stems in EFFECT_QUESTIONS.items():
        cond(_slots(stems, None), (OPENING,), (a,), OPENING)
    block_keys = list(params) + [RESULT, OPENING]

    def members(block: str) -> list[_Slot]:
        return [c.slot for q, c in conds.items() if block_of[q] == block]

    # Blocks a rule links are posed together, and a free question a rule
    # links to a block's question moves into that block.
    root = {b: b for b in block_keys}

    def find(b: str) -> str:
        while root[b] != b:
            b = root[b]
        return b

    pulled: dict[str, str] = {}
    candidates = [members(p) + members(RESULT) for p in params]
    candidates.append(members(RESULT) + members(OPENING))
    for cand in candidates:
        slots = cand + free
        for idx, _ in _components(slots, rules, ctx):
            touched = sorted({block_of[slots[i].question.id] for i in idx
                              if i < len(cand)}, key=block_keys.index)
            for b in touched[1:]:
                root[find(b)] = find(touched[0])
            if touched:
                for i in idx:
                    if i >= len(cand):
                        pulled.setdefault(slots[i].question.id, touched[0])
    by_root: dict[str, list[str]] = {}
    for q, b in pulled.items():
        by_root.setdefault(find(b), []).append(q)
    if sum(len(v) for v in by_root.values()) != len(pulled):
        raise AssertionError("a free question moves into two blocks")

    groups: dict[str, Group] = {}
    applied: set[str] = set()

    def add(slots: list[_Slot]) -> tuple[str, ...]:
        slots = _order(slots)
        ids = []
        for idx, mine in _components(slots, rules, ctx):
            applied.update(r.id for r in mine)
            g = _group(slots, idx, mine)
            if g.id in groups and groups[g.id] != g:
                raise AssertionError(f"two groups named {g.id!r}")
            groups[g.id] = g
            ids.append(g.id)
        return tuple(ids)

    top = list(add([s for s in pool
                    if s.question.id not in pulled]))
    single: dict[tuple[str, str], list[str]] = {}
    joint: dict[tuple[str, ...], dict[tuple[str, ...], list[str]]] = {}
    for b in dict.fromkeys(find(k) for k in block_keys):
        mine = [c for q, c in conds.items() if find(block_of[q]) == b]
        moved = [s for s in free if s.question.id in by_root.get(b, [])]
        if not mine:
            continue
        bparents = [q for q in parent_ids
                    if any(q in c.parents for c in mine)]
        combos = list(itertools.product(*(answers_of[q]
                                          for q in bparents)))
        present: dict[tuple[str, ...], tuple[str, ...]] = {}
        for combo in combos:
            at = dict(zip(bparents, combo))
            here = [c.slot for c in mine
                    if tuple(at[q] for q in c.parents) in c.combos]
            present[combo] = add(here + moved)
        _place(bparents, combos, present, top, single, joint)

    gates = []
    for q in parent_ids:
        if q not in groups or groups[q].question_ids != (q,):
            raise AssertionError(f"parent {q!r} is not a question alone")
        gates.append(Gate.of(q, {(a,): tuple(single.get((q, a), ()))
                                 for a in answers_of[q]}))
    joint_gates = tuple(
        JointGate(ps, tuple((a, tuple(by.get(a, ()))) for a in
                            itertools.product(*(answers_of[q]
                                                for q in ps))))
        for ps, by in joint.items())

    for r in rules:
        if r.id not in applied:
            notes.append(f"{r.id} not applied: "
                         f"{_not_applied(r, ctx, len(params))}")

    questions: dict[str, Question] = {}
    stem_of: dict[str, str] = {}
    for s in pool + [c.slot for c in conds.values()]:
        questions.setdefault(s.question.id, s.question)
        stem_of.setdefault(s.question.id, s.stem)
    return Posed(
        version=VERSION, function=function, parameters=tuple(params),
        questions=tuple(questions.values()),
        groups=tuple(groups.values()), gates=tuple(gates),
        joint_gates=joint_gates, top=tuple(top),
        stem_of=tuple(stem_of.items()), source_read=source_read,
        notes=tuple(notes))


def _place(parents: Sequence[str], combos: Sequence[tuple[str, ...]],
           present: Mapping[tuple[str, ...], tuple[str, ...]],
           top: list[str], single: dict[tuple[str, str], list[str]],
           joint: dict[tuple[str, ...], dict[tuple[str, ...], list[str]]]
           ) -> None:
    """Places each group posed under a combination of the parents'
    answers under the fewest parents whose answers alone decide whether
    it is posed: at the top, under answers of one parent, or under
    combinations of several. Each group is placed under one set of
    parents, so every combination poses exactly the groups found under
    it, each once."""
    where: dict[str, set[tuple[str, ...]]] = {}
    for combo, ids in present.items():
        for g in ids:
            where.setdefault(g, set()).add(combo)
    subsets = [s for n in range(len(parents) + 1)
               for s in itertools.combinations(range(len(parents)), n)]
    placed: dict[tuple[tuple[int, ...], tuple[str, ...]], list[str]] = {}
    for combo in combos:
        for g in present[combo]:
            for s in subsets:
                keys = {tuple(c[i] for i in s) for c in where[g]}
                if all((c in where[g]) == (tuple(c[i] for i in s) in keys)
                       for c in combos):
                    ids = placed.setdefault(
                        (s, tuple(combo[i] for i in s)), [])
                    if g not in ids:
                        ids.append(g)
                    break
    for combo in combos:
        got = [g for s in subsets
               for g in placed.get((s, tuple(combo[i] for i in s)), [])]
        if sorted(got) != sorted(present[combo]):
            raise AssertionError("groups cannot be placed under the "
                                 "parents without repeating one")
    for (s, key), ids in placed.items():
        if not s:
            top += [g for g in ids if g not in top]
        elif len(s) == 1:
            have = single.setdefault((parents[s[0]], key[0]), [])
            have += [g for g in ids if g not in have]
        else:
            ps = tuple(parents[i] for i in s)
            joint.setdefault(ps, {}).setdefault(key, []).extend(ids)
