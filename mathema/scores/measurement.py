# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    The measurement of one source tree, schema `measurement/1`: what was
    measured (`Identity`), which functions were counted (`Population`),
    the four scores each with a state (`Score`), and a row per function
    (`FunctionRow`) carrying its form, what it depends on, whether its
    record is current, its claims and its own scores.

    Every value here is frozen and converts to and from the JSON-shaped
    dictionary of the document with `to_dict` and `from_dict`. Reading a
    document checks the schema's rules and raises `MeasurementError` on
    the first one it breaks.

Notes:
    A score's state is `measured` (it has a number), `at least` (its
    number is a lower bound, with a reason), `not measured` (it has a
    reason and no number) or `not current` (no number). A number never
    stands where nothing was measured.

    A function's state is `current`, `not current` (with the trigger
    words verify gives in `why`), `unrecorded`, `could not import` or
    `unresolvable` (with the error in `reason`).

    A population's targets are null, every function under the root, or
    a list of dotted module or package names, each of which may name
    one function as `module:qualname`.

    A claim's `meaning` is the gate's reading of its verdict (a verdict
    family, or `accepted risk`, `suggestion`, `foreign grammar`), and
    its `refutation` says whether a refutation was found and corroborated
    by a run (`corroborated`) or found and not reproduced by any run
    (`not reproduced`, recorded with the verdict `unknown`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SCHEMA = "measurement/1"
SCORES = ("coverage", "intent", "clarity", "overall")
SCORE_STATES = ("measured", "at least", "not measured", "not current")
FUNCTION_STATES = ("current", "not current", "unrecorded", "could not import",
                   "unresolvable")
REFUTATIONS = ("corroborated", "not reproduced")
TRANSITION_ACTIONS = ("fail", "warn", "pass")

# The claim meanings the gate fails in every mode.
BLOCKING = ("falsified", "unknown")


class MeasurementError(ValueError):
    """A measurement document that breaks a rule of its schema."""


def frozen(value: Any) -> Any:
    """Intent:
        A JSON-shaped value with every list turned into a tuple, at any
        depth; mappings stay mappings with their values frozen.
    """
    if isinstance(value, (list, tuple)):
        return tuple(frozen(v) for v in value)
    if isinstance(value, Mapping):
        return {str(k): frozen(v) for k, v in value.items()}
    return value


def thawed(value: Any) -> Any:
    """Intent:
        A frozen value as JSON shapes it: every tuple a list, at any depth.
    """
    if isinstance(value, (list, tuple)):
        return [thawed(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): thawed(v) for k, v in value.items()}
    return value


def _need(doc: Any, kind: type, what: str) -> Any:
    """Intent:
        `doc` when it is a `kind`, else a `MeasurementError` naming `what`.
    """
    if not isinstance(doc, kind):
        raise MeasurementError(f"{what} must be a {kind.__name__}, not {doc!r}")
    return doc


def _one_of(value: Any, allowed: tuple, what: str) -> Any:
    """Intent:
        `value` when it is one of `allowed`, else a `MeasurementError`
        naming `what`, the value and what is allowed.
    """
    if value not in allowed:
        raise MeasurementError(
            f"{what} {value!r} is not one of {', '.join(map(str, allowed))}")
    return value


@dataclass(frozen=True, init=False)
class Settings:
    """Intent:
        The thresholds a score was computed under: the defaults when
        `changed` is empty, else each value that differs from the
        default, by its plain name, as `(name, value)` pairs in name
        order.
    """
    changed: tuple[tuple[str, Any], ...] = ()

    def __init__(self, changed: Mapping[str, Any] | tuple = ()) -> None:
        items = changed.items() if isinstance(changed, Mapping) else changed
        object.__setattr__(self, "changed",
                           tuple(sorted((str(k), frozen(v)) for k, v in items)))

    @classmethod
    def of(cls, changes: Mapping[str, Any] | None) -> Settings:
        """The settings for a score's own `changes` from its defaults
        (`intent.Settings.changes()`), None meaning the defaults."""
        return cls(changes or {})

    def to_dict(self) -> str | dict:
        """`"defaults"`, or `{"changed": {name: value}}`."""
        if not self.changed:
            return "defaults"
        return {"changed": {k: thawed(v) for k, v in self.changed}}

    @classmethod
    def from_dict(cls, doc: Any) -> Settings:
        """The settings stated by `doc` (`to_dict`'s form)."""
        if doc == "defaults":
            return cls()
        changed = _need(doc, dict, "settings").get("changed")
        if not _need(changed, dict, "changed settings"):
            raise MeasurementError("changed settings must name at least one value")
        return cls(changed)

    def said(self) -> str:
        """The settings in plain words: `defaults`, or each changed
        value as `name: value`."""
        if not self.changed:
            return "defaults"
        return ", ".join(f"{k}: {_said_value(v)}" for k, v in self.changed)


def _said_value(value: Any) -> str:
    """Intent:
        A JSON-shaped value as plain text, lists in brackets.
    """
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_said_value(v) for v in value) + "]"
    if isinstance(value, str):
        return value
    return repr(value) if isinstance(value, float) else str(value)


@dataclass(frozen=True)
class Identity:
    """Intent:
        What a measurement measured: the project `root`'s name, the
        `commit` (None when the tree is not a clean commit), the `tree`
        digest over every measured source file, the `mathema` version,
        the definition tag of coverage, intent and clarity
        (`definitions`; overall has none of its own), the settings
        each score was computed under (`settings`, a score not named
        reads as its defaults), the digest of the run evidence used
        (`evidence`, None when none was), and the budget the clarity
        reading ran under (`budget`: its `meter`, and the limits it set,
        such as the seconds of each step's cap and of a function's whole
        reading; None when not recorded).
    """
    root: str
    commit: str | None
    tree: str
    mathema: str
    definitions: Mapping[str, str]
    settings: Mapping[str, Settings]
    evidence: str | None
    budget: Mapping[str, Any] | None = None

    def settings_of(self, score: str) -> Settings:
        """The settings `score` was computed under."""
        return self.settings.get(score) or Settings()

    def to_dict(self) -> dict:
        """The identity as the document states it."""
        return {"root": self.root, "commit": self.commit, "tree": self.tree,
                "mathema": self.mathema, "definitions": dict(self.definitions),
                "settings": {k: v.to_dict() for k, v in self.settings.items()},
                "evidence": self.evidence,
                "budget": thawed(self.budget) if self.budget is not None else None}

    @classmethod
    def from_dict(cls, doc: Any) -> Identity:
        """The identity stated by `doc`."""
        doc = _need(doc, dict, "identity")
        definitions = _need(doc.get("definitions"), dict, "definitions")
        settings = _need(doc.get("settings", {}), dict, "settings")
        for name in list(definitions) + list(settings):
            _one_of(name, SCORES, "score")
        return cls(root=str(doc.get("root") or ""), commit=doc.get("commit"),
                   tree=_need(doc.get("tree"), str, "identity tree"),
                   mathema=str(doc.get("mathema") or ""),
                   definitions={k: str(v) for k, v in definitions.items()},
                   settings={k: Settings.from_dict(v) for k, v in settings.items()},
                   evidence=doc.get("evidence"),
                   budget=(frozen(_need(doc["budget"], dict, "budget"))
                           if doc.get("budget") is not None else None))


RULE_UNDER = "functions defined under "


def in_scope(key: str, targets: Sequence[str] | None) -> bool:
    """Intent:
        Whether `key` lies under one of `targets` (a module or package,
        or `module:qualname`); every key does when there are none.
    """
    if not targets:
        return True
    for t in targets:
        if ":" in t:
            mod, qual = t.split(":", 1)
            if key == f"{mod}.{qual}":
                return True
        elif key == t or key.startswith(t + "."):
            return True
    return False


def _is_target(name: Any) -> bool:
    """Intent:
        Whether `name` is a target as `measure` takes one: a dotted
        module or package name, or one followed by `:` and the dotted
        qualified name of a function in that module (`module:qualname`).
        A module name ending `.py` is a file's spelling, which `measure`
        refuses (`audit.discover`), so it is not a target.
    """
    if not isinstance(name, str):
        return False
    parts = name.split(":")
    return len(parts) <= 2 and not parts[0].endswith(".py") and all(
        part and all(seg.isidentifier() for seg in part.split(".")) for part in parts)


def _check_targets(listed: Any, kind: type | tuple[type, ...] = (list, tuple)) -> None:
    """Intent:
        Nothing when `listed` is a `kind` holding only targets
        (`_is_target`), else a `MeasurementError` naming what breaks the
        rule.
    """
    if not isinstance(listed, kind):
        raise MeasurementError(
            f"population targets must be a list of dotted names or null, "
            f"not {listed!r}")  # :draft
    for name in listed:
        if not _is_target(name):
            raise MeasurementError(
                f"population targets name {name!r}, which is not a dotted "
                f"module name or module:qualname")  # :draft


def _targets_of(doc: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Intent:
        The targets a population document states: its `targets`, sorted,
        when it has the field; else the names its rule lists after
        `functions defined under `; else None, the whole root. A target
        that is not a dotted name or `module:qualname`, or a `targets`
        that is neither a list nor null, raises `MeasurementError`.
    """
    if "targets" in doc:
        listed = doc["targets"]
        if listed is None:
            return None
        _check_targets(listed, list)
        return tuple(sorted(listed)) or None
    rule = str(doc.get("rule") or "")
    if rule.startswith(RULE_UNDER):
        names = [n.strip() for n in rule[len(RULE_UNDER):].split(",") if n.strip()]
        _check_targets(names)
        return tuple(sorted(names)) or None
    return None


@dataclass(frozen=True)
class Population:
    """Intent:
        Which functions were counted: the `rule` that chose them, how
        many (`count`), what was left out and why (`excluded`), and the
        `targets` they were chosen under, a sorted tuple of module or
        package names, or None for every function under the root.
    """
    rule: str
    count: int
    excluded: Mapping[str, Any] = field(default_factory=dict)
    targets: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.targets is not None:
            _check_targets(self.targets)

    def to_dict(self) -> dict:
        """The population as the document states it."""
        return {"rule": self.rule, "count": self.count,
                "excluded": thawed(self.excluded),
                "targets": list(self.targets) if self.targets is not None else None}

    @classmethod
    def from_dict(cls, doc: Any) -> Population:
        """The population stated by `doc`."""
        doc = _need(doc, dict, "population")
        return cls(rule=str(doc.get("rule") or ""),
                   count=_need(doc.get("count"), int, "population count"),
                   excluded=frozen(doc.get("excluded") or {}),
                   targets=_targets_of(doc))


@dataclass(frozen=True)
class Score:
    """Intent:
        One score: its `value` between 0 and 1 when `state` is
        `measured` or `at least` (a lower bound), else None; `reason`
        says why a score is a lower bound or not measured.
    """
    value: float | None
    state: str
    reason: str | None = None

    def __post_init__(self) -> None:
        _one_of(self.state, SCORE_STATES, "score state")
        if self.state in ("measured", "at least"):
            if self.value is None:
                raise MeasurementError(f"a score that is {self.state} must have a value")
        elif self.value is not None:
            raise MeasurementError(f"a score that is {self.state} has no value")
        if self.state in ("not measured", "at least") and not self.reason:
            raise MeasurementError(f"a score that is {self.state} must say why")

    @property
    def measured(self) -> bool:
        """Whether the score has a number."""
        return self.state == "measured"

    def to_dict(self) -> dict:
        """The score as the document states it."""
        out: dict = {"value": self.value, "state": self.state}
        if self.reason is not None:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, doc: Any) -> Score:
        """The score stated by `doc`."""
        doc = _need(doc, dict, "score")
        return cls(value=doc.get("value"), state=doc.get("state"),
                   reason=doc.get("reason"))


@dataclass(frozen=True)
class FunctionDependency:
    """Intent:
        A function this one depends on, by its `key` and its `form` as
        measured.
    """
    key: str
    form: str

    def to_dict(self) -> dict:
        """The dependency as the document states it."""
        return {"key": self.key, "form": self.form}


@dataclass(frozen=True)
class ConstantDependency:
    """Intent:
        A module constant this function reads, by its `name` and its
        `value` as measured.
    """
    name: str
    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", frozen(self.value))

    def to_dict(self) -> dict:
        """The dependency as the document states it."""
        return {"constant": self.name, "value": thawed(self.value)}


Dependency = FunctionDependency | ConstantDependency


def dependency_from_dict(doc: Any) -> Dependency:
    """Intent:
        The dependency stated by `doc`: a constant when it names one,
        else a function.
    """
    doc = _need(doc, dict, "dependency")
    if "constant" in doc:
        return ConstantDependency(name=str(doc["constant"]), value=doc.get("value"))
    return FunctionDependency(key=_need(doc.get("key"), str, "dependency key"),
                              form=_need(doc.get("form"), str, "dependency form"))


@dataclass(frozen=True)
class Transition:
    """Intent:
        An open transition on a claim: its `kind` (`regressed`,
        `weakened`, `strengthened`, `fixed`), the verdict it moved from
        (`frm`) and `to`, its `cause`, and what verify's lenient gate
        does with it (`action`: `fail`, `warn` or `pass`).
    """
    kind: str
    frm: str
    to: str
    cause: str
    action: str

    def __post_init__(self) -> None:
        _one_of(self.action, TRANSITION_ACTIONS, "transition action")

    @property
    def move(self) -> tuple[str, str, str]:
        """The move the transition records, without its cause."""
        return self.kind, self.frm, self.to

    def to_dict(self) -> dict:
        """The transition as the document states it."""
        return {"kind": self.kind, "from": self.frm, "to": self.to,
                "cause": self.cause, "action": self.action}

    @classmethod
    def from_dict(cls, doc: Any) -> Transition:
        """The transition stated by `doc`."""
        doc = _need(doc, dict, "transition")
        return cls(kind=str(doc.get("kind") or ""), frm=str(doc.get("from") or ""),
                   to=str(doc.get("to") or ""), cause=str(doc.get("cause") or ""),
                   action=doc.get("action"))


@dataclass(frozen=True)
class Claim:
    """Intent:
        A live claim on a function: its `name` and `statement`, its
        `verdict` as recorded, the `route` that decided it, `n` (the
        points tried, when it was sampled), its gate `meaning`, its
        `refutation` mark (None, `corroborated` or `not reproduced`),
        and its open `transitions`.
    """
    name: str
    statement: str
    verdict: str
    route: str | None
    n: int | None
    meaning: str
    refutation: str | None = None
    transitions: tuple[Transition, ...] = ()

    def __post_init__(self) -> None:
        if self.refutation is not None:
            _one_of(self.refutation, REFUTATIONS, "refutation")

    @property
    def failing(self) -> tuple[Transition, ...]:
        """The open transitions verify's lenient gate fails."""
        return tuple(t for t in self.transitions if t.action == "fail")

    @property
    def blocks(self) -> bool:
        """Whether verify fails a claim in this state in every mode: its
        meaning is falsified or unknown, or a transition on it fails."""
        return self.meaning in BLOCKING or bool(self.failing)

    def to_dict(self) -> dict:
        """The claim as the document states it."""
        return {"name": self.name, "statement": self.statement,
                "verdict": self.verdict, "route": self.route, "n": self.n,
                "meaning": self.meaning, "refutation": self.refutation,
                "transitions": [t.to_dict() for t in self.transitions]}

    @classmethod
    def from_dict(cls, doc: Any) -> Claim:
        """The claim stated by `doc`."""
        doc = _need(doc, dict, "claim")
        return cls(name=_need(doc.get("name"), str, "claim name"),
                   statement=str(doc.get("statement") or ""),
                   verdict=str(doc.get("verdict") or ""), route=doc.get("route"),
                   n=doc.get("n"), meaning=str(doc.get("meaning") or ""),
                   refutation=doc.get("refutation"),
                   transitions=tuple(Transition.from_dict(t)
                                     for t in doc.get("transitions") or ()))


@dataclass(frozen=True)
class Clarity:
    """Intent:
        A function's clarity profile: the bits its questions pose
        (`posed`), the bits its evidence settles (`settled`), and the
        same split by aspect (`aspects`).
    """
    posed: float
    settled: float
    aspects: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The profile as the document states it."""
        return {"posed": self.posed, "settled": self.settled,
                "aspects": thawed(self.aspects)}

    @classmethod
    def from_dict(cls, doc: Any) -> Clarity:
        """The profile stated by `doc`."""
        doc = _need(doc, dict, "clarity")
        return cls(posed=doc.get("posed"), settled=doc.get("settled"),
                   aspects=frozen(doc.get("aspects") or {}))


@dataclass(frozen=True)
class Retirement:
    """Intent:
        A row of a record's retirement sections (`discoveries`,
        `historical`, `superseded`): the `section`, the retired claim's
        `name`, and whether an acceptance moved it there (`accepted`, the
        row carries an `accepted` block). A row no acceptance wrote
        retires nothing.
    """
    section: str
    name: str
    accepted: bool = True

    @property
    def label(self) -> str:
        """The row as `section:name`."""
        return f"{self.section}:{self.name}"

    def to_dict(self) -> dict:
        """The row as the document states it."""
        return {"section": self.section, "name": self.name, "accepted": self.accepted}

    @classmethod
    def from_dict(cls, doc: Any) -> Retirement:
        """The row stated by `doc`."""
        doc = _need(doc, dict, "retirement row")
        return cls(section=_need(doc.get("section"), str, "retirement section"),
                   name=str(doc.get("name") or ""),
                   accepted=bool(doc.get("accepted", True)))


@dataclass(frozen=True)
class FunctionRow:
    """Intent:
        One function as measured: its `form` and `sig` identities, what
        it depends on (`depends`), its `state`, verify's trigger words
        when it is not current (`why`), the error when it could not be
        imported or resolved (`reason`), its live `claims`, its own
        `scores`, its `clarity` profile (None when not scored), the
        rows of its record's retirement sections (`retired`), and the
        error verify reported when the measurement's own verify run hit
        an internal error on it (`verify_failed`, None otherwise).
    """
    form: str
    sig: str | None
    depends: tuple[Dependency, ...]
    state: str
    why: tuple[str, ...] = ()
    reason: str | None = None
    claims: tuple[Claim, ...] = ()
    scores: Mapping[str, Score] = field(default_factory=dict)
    clarity: Clarity | None = None
    retired: tuple[Retirement, ...] = ()
    verify_failed: str | None = None

    def __post_init__(self) -> None:
        _one_of(self.state, FUNCTION_STATES, "function state")
        for name in self.scores:
            _one_of(name, SCORES, "score")

    def to_dict(self) -> dict:
        """The row as the document states it."""
        return {"form": self.form, "sig": self.sig,
                "depends": [d.to_dict() for d in self.depends],
                "state": self.state, "why": list(self.why), "reason": self.reason,
                "claims": [c.to_dict() for c in self.claims],
                "scores": {k: v.to_dict() for k, v in self.scores.items()},
                "clarity": self.clarity.to_dict() if self.clarity else None,
                "retired": [r.to_dict() for r in self.retired],
                "verify_failed": self.verify_failed}

    @classmethod
    def from_dict(cls, doc: Any) -> FunctionRow:
        """The row stated by `doc`."""
        doc = _need(doc, dict, "function row")
        clarity = doc.get("clarity")
        return cls(form=_need(doc.get("form"), str, "function form"),
                   sig=doc.get("sig"),
                   depends=tuple(dependency_from_dict(d) for d in doc.get("depends") or ()),
                   state=doc.get("state"),
                   why=tuple(str(w) for w in doc.get("why") or ()),
                   reason=doc.get("reason"),
                   claims=tuple(Claim.from_dict(c) for c in doc.get("claims") or ()),
                   scores={k: Score.from_dict(v)
                           for k, v in (doc.get("scores") or {}).items()},
                   clarity=Clarity.from_dict(clarity) if clarity is not None else None,
                   retired=tuple(Retirement.from_dict(r) for r in doc.get("retired") or ()),
                   verify_failed=doc.get("verify_failed"))


@dataclass(frozen=True)
class Measurement:
    """Intent:
        The measurement of one source tree: its `identity`, `population`,
        the four `scores` by name, and a row per function by key.
    """
    identity: Identity
    population: Population
    scores: Mapping[str, Score]
    functions: Mapping[str, FunctionRow]

    def __post_init__(self) -> None:
        for name in self.scores:
            _one_of(name, SCORES, "score")

    def to_dict(self) -> dict:
        """The measurement as its JSON document, schema `measurement/1`."""
        return {"schema": SCHEMA, "identity": self.identity.to_dict(),
                "population": self.population.to_dict(),
                "scores": {k: v.to_dict() for k, v in self.scores.items()},
                "functions": {k: v.to_dict() for k, v in sorted(self.functions.items())}}

    @classmethod
    def from_dict(cls, doc: Any) -> Measurement:
        """The measurement stated by the document `doc`."""
        doc = _need(doc, dict, "measurement")
        if doc.get("schema") != SCHEMA:
            raise MeasurementError(
                f"the document's schema is {doc.get('schema')!r}, not {SCHEMA}")
        return cls(identity=Identity.from_dict(doc.get("identity")),
                   population=Population.from_dict(doc.get("population")),
                   scores={k: Score.from_dict(v)
                           for k, v in _need(doc.get("scores"), dict, "scores").items()},
                   functions={str(k): FunctionRow.from_dict(v)
                              for k, v in _need(doc.get("functions"), dict,
                                                "functions").items()})
