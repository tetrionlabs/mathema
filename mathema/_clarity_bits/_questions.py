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
- the gates: the kind of each parameter gates the questions that exist
  only under a kind (`KIND_QUESTIONS`, and `SOLO_KIND_QUESTIONS` for a
  function of one parameter), and the opening Effects question gates
  the effect families and determinism (`EFFECT_QUESTIONS`).

Two sets of rules decide the groups. `CHARACTER_RULES` and
`EFFECT_RULES` hold within one aspect and always apply. The
implication table passed to `pose` holds the rules across aspects; it
may be empty, and `RESULTS7_IMPLICATIONS` is the table measured on the
example functions. A rule that links a parameter's questions with the
function's own questions is applied to a function of one parameter
only; with more parameters those questions stay apart and the result
says so in its notes.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import itertools
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from mathema._clarity_bits._types import Gate, Group, Question, Rules

VERSION = "draft-1"
"""The version of the question list and of the posing rules."""

KINDS = Rules().kinds
"""The five kinds of a parameter or of a result."""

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
    QuestionType("domain.kind", "domain", WHOLE, PARAMETER, KINDS,
                 "What kind of value is the parameter?"),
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
                 "kind?"),
    # Mapping
    QuestionType("mapping.result_kind", "mapping", WHOLE, FUNCTION, KINDS,
                 "What kind of value is the result?"),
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

KIND_QUESTIONS: Mapping[str, tuple[str, ...]] = {
    "number": ("domain.missing", "mapping.form", "character.direction",
               "character.curvature", "character.mirrored",
               "execution.representable"),
    "text": ("domain.empty", "mapping.size"),
    "sequence": ("domain.missing", "domain.empty", "mapping.size",
                 "character.list_order", "character.shift"),
    "mapping": ("domain.empty", "mapping.size"),
    "other": (),
}
"""The per-parameter questions posed under each kind of the parameter."""

SOLO_KIND_QUESTIONS: Mapping[str, tuple[str, ...]] = {
    "number": ("character.applied_twice",),
    "text": ("character.applied_twice",),
    "sequence": ("character.applied_twice",),
    "mapping": ("character.applied_twice",),
    "other": (),
}
"""The per-parameter questions posed under each kind when the function
has exactly one parameter."""

UNGATED_PARAMETER_QUESTIONS = ("domain.kind", "domain.absent")
"""The per-parameter questions posed whatever the parameter's kind."""

FUNCTION_QUESTIONS = ("domain.refuses", "mapping.result_kind",
                      "mapping.bounded_below", "mapping.bounded_above",
                      "mapping.no_value", "mapping.pieces",
                      "execution.accurate")
"""The questions posed once for every function."""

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
          "RK": "mapping.result_kind", "NV": "mapping.no_value",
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
    _imp("R14", "RK NV",
         "kind of result text, sequence or mapping: the result is never "
         "no value",
         lambda a: _a(a, "RK") not in ("text", "sequence", "mapping")
         or _a(a, "NV") == "no"),
    _imp("R15", "MI RF",
         "missing policy raises: the function refuses some input of its "
         "declared kind",
         lambda a: _a(a, "MI") != "raises"
         or _a(a, "RF") == "refuses some"),
)
"""The implications across questions measured on the example
functions, stated on the whole real line. No rule here links the
questions of two parameters."""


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
class Posed:
    """The questions posed for one function.

    `top` holds the ids of the groups posed whatever any gate's parent
    answers, the gate parents among them; every other group is posed
    only under the answers of a gate that list it. `stem_of` maps each
    question id to its type's stem. `source_read` is False when the
    source could not be read, so that only what the signature allows
    is posed; `notes` say what was left out and why.
    """

    version: str
    function: str
    parameters: tuple[str, ...]
    questions: tuple[Question, ...]
    groups: tuple[Group, ...]
    gates: tuple[Gate, ...]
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

    def group_of(self, question_id: str,
                 under: tuple[str, str] | None = None) -> Group:
        """The group holding a question: at the top, or with `under` a
        (gate parent id, answer) pair, among that answer's children."""
        if under is None:
            ids: Iterable[str] = self.top
        else:
            gate = next(g for g in self.gates if g.parent == under[0])
            ids = gate.children((under[1],))
        for gid in ids:
            g = self.group(gid)
            if question_id in g.question_ids:
                return g
        raise KeyError(question_id)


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


def _calls(fn: Callable[..., object], node: ast.AST) -> _Calls:
    scope = _scope(fn)
    local = _local_names(node)
    sites = sorted((n for n in ast.walk(node) if isinstance(n, ast.Call)),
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


def _binding(rule: Implication, slots: Sequence[_Slot],
             solo: bool, per_parameter: frozenset[str]
             ) -> list[int] | None:
    if rule.solo and not solo:
        return None
    at = []
    for role in rule.roles:
        hits = [i for i, s in enumerate(slots) if s.stem == role]
        if len(hits) != 1:
            return None
        at.append(hits[0])
    mixed = {r in per_parameter for r in rule.roles}
    if len(mixed) > 1 and not solo:
        return None
    return at


def _components(slots: Sequence[_Slot], rules: Sequence[Implication],
                solo: bool) -> list[tuple[list[int], list[Implication]]]:
    per_parameter = frozenset(t.stem for t in QUESTION_TYPES
                              if t.per == PARAMETER)
    parent = list(range(len(slots)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    used: list[tuple[Implication, list[int]]] = []
    for rule in rules:
        at = _binding(rule, slots, solo, per_parameter)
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

    def key(s: _Slot) -> int:
        if s.stem.startswith("effects.kind."):
            return rank["effects.kind"]
        return rank[s.stem]

    return sorted(slots, key=key)


def pose(fn: Callable[..., object],
         implications: Sequence[Implication] = ()) -> Posed:
    """The questions, groups and gates of `fn`, from its signature and
    source alone; `fn` is never called.

    `implications` is the table of rules across aspects (empty by
    default; `RESULTS7_IMPLICATIONS` is the measured table). The rules
    within an aspect always apply. Annotations do not change what is
    posed: a declared kind is evidence about the kind question.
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
    solo = len(params) == 1 and not variadic

    node = _function_node(fn)
    source_read = node is not None
    calls = _calls(fn, node) if node is not None else _Calls((), False)
    if not source_read:
        notes.append("source not readable: dependencies and recursion "
                     "not posed")

    rules = list(CHARACTER_RULES) + list(EFFECT_RULES) + list(implications)
    per_parameter = frozenset(t.stem for t in QUESTION_TYPES
                              if t.per == PARAMETER)
    if not solo and params:
        apart = sorted({r.id for r in implications
                        if len({s in per_parameter for s in r.roles}) > 1})
        if apart:
            notes.append("rules linking a parameter's questions with the "
                         "function's apply to one parameter only, not "
                         "applied: " + ", ".join(apart))

    # The pool of questions posed whatever any gate answers.
    pool: list[_Slot] = []
    for p in params:
        pool += _slots(UNGATED_PARAMETER_QUESTIONS, p)
    pool += _slots(FUNCTION_QUESTIONS, None)
    if len(params) >= 2:
        pool += _slots(MANY_PARAMETER_QUESTIONS, None)
    pool += _slots(("effects.opening",), None)
    if calls.recursive:
        pool += _slots(("execution.recursion_ends",), None)
    pool += [_Slot(_question("dependencies.seam", s), "dependencies.seam")
             for s in calls.seams]
    parents = {_qid("domain.kind", p) for p in params} | {"effects.opening"}

    def branch(p: str, kind: str) -> list[_Slot]:
        stems = KIND_QUESTIONS[kind] + (SOLO_KIND_QUESTIONS[kind]
                                        if solo else ())
        return _slots(stems, p)

    # With one parameter, the pool questions a rule links to a gated
    # question move under the gate, posed in every branch.
    pulled: set[str] = set()
    if solo:
        for kind in KINDS:
            mine = branch(params[0], kind)
            cand = mine + [s for s in pool
                           if s.question.id not in parents]
            for members, _ in _components(cand, rules, solo):
                if any(i < len(mine) for i in members):
                    pulled |= {cand[i].question.id for i in members
                               if i >= len(mine)}

    groups: dict[str, Group] = {}

    def add(slots: list[_Slot]) -> tuple[str, ...]:
        slots = _order(slots)
        ids = []
        for members, mine in _components(slots, rules, solo):
            g = _group(slots, members, mine)
            if g.id in groups and groups[g.id] != g:
                raise AssertionError(f"two groups named {g.id!r}")
            groups[g.id] = g
            ids.append(g.id)
        return tuple(ids)

    top = add([s for s in pool if s.question.id not in pulled])
    moved = [s for s in pool if s.question.id in pulled]
    gates = []
    for p in params:
        children = {(k,): add(branch(p, k) + moved) for k in KINDS}
        gates.append(Gate.of(_qid("domain.kind", p), children))
    gates.append(Gate.of("effects.opening", {
        (a,): add(_slots(stems, None))
        for a, stems in EFFECT_QUESTIONS.items()}))
    for gid in parents:
        g = groups[gid]
        if g.question_ids != (gid,):
            raise AssertionError(f"gate parent {gid!r} is tied to "
                                 f"another question")

    questions: dict[str, Question] = {}
    stem_of: dict[str, str] = {}
    every = pool + [s for p in params for k in KINDS for s in branch(p, k)] \
        + [s for stems in EFFECT_QUESTIONS.values()
           for s in _slots(stems, None)]
    for s in every:
        questions.setdefault(s.question.id, s.question)
        stem_of.setdefault(s.question.id, s.stem)
    return Posed(
        version=VERSION, function=function, parameters=tuple(params),
        questions=tuple(questions.values()),
        groups=tuple(groups.values()), gates=tuple(gates), top=top,
        stem_of=tuple(stem_of.items()), source_read=source_read,
        notes=tuple(notes))
