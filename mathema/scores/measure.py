# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    `measure`: the measurement of one source tree (schema
    `measurement/1`, `measurement.Measurement`), read from the project's
    source, its committed records and, when given, the evidence of a
    test run.

Notes:
    The population is every function defined under `targets`, or with
    no targets every function defined under the project root, claimed
    or not. A key whose function is defined outside the root, a library
    function, is not a row and its source does not enter the tree
    digest; it is listed among the dependencies of the functions that
    call it. A claimed key under the same scope that does not resolve
    is a row too, in the state the freshness test gives it (`could not
    import`, `unresolvable`). The project is imported with its root,
    and `root/src` when it exists, on the import path; a module of the
    project that fails to import is listed with its error in the
    population's `excluded`, under `could not import`.

    Each row's state is what `mathema verify` would find before checking
    anything (`_freshness.read_freshness`), read over every claimed key
    of the project and then narrowed to the targets. Unless `ignore_current` is
    set, the keys that are not current or unrecorded are checked first
    (`verify.verify_project` with `only`), and the freshness is read
    again. A key on which that verify run hit an internal error keeps
    the state the freshness gives it, and its row carries verify's
    error (`verify_failed`, `verify_failures`). The freshness states `locked changed`, `lock out of step`
    and `unreadable` are read as `not current`, the state named first
    in `why`.

    A row's form and dependencies are read from the live function as
    verify reads them (`analyze`, `inventory.function_dependencies`);
    for a key that does not resolve, the form is read from its module's
    source when that parses, else from its record. Its claims are its
    record's claim rows, each read with the meaning verify's gate gives
    it and its open transitions with the action verify's lenient gate
    takes; its retirement rows are its record's `discoveries`,
    `historical` and `superseded` rows.

    Per function, intent is read from the source (`scores.intent`), its
    tags resolved against the project's requirements documents
    (`_tag_sources`),
    coverage from the coverage report or the run evidence unioned with
    the lines checked claims reached (`scores.coverage`), and clarity by
    posing the function's questions and reading the engine and its
    record (`scores.clarity.score.score_function`). A function that is
    not current has coverage and clarity `not current`. A function
    whose coverage step stopped at its cap has coverage `not measured`,
    with a coverage report or without one. The codebase figures are:
    coverage, covered over statement lines summed over the functions
    whose coverage was read; intent, the mean of the function figures;
    clarity, settled over posed bits pooled over the functions whose
    clarity reads measured; overall, `scores.overall.overall` of the
    three. The codebase coverage and clarity each pool only those
    functions, and their reason counts every function left out, by
    reason (`_counted`): for coverage, a coverage step stopped at its
    cap or no statement line to read; for clarity, each reason its
    clarity is not measured (`_left_out`); for both, a key with no live
    function, by its state. A codebase figure is not current when a
    function it counts is not current.

    A function's clarity is read from the per-function clarity cache
    (`clarity_cache`) when nothing it is computed from moved, and is the
    engine's otherwise; a cached clarity is the one the engine gives.
    With `ignore_current` the cache is read and never written, so
    nothing under `.mathema` is written.

    `budget`, when given, is the seconds the measurement may take from
    its start: a function reached after it has run out keeps its row,
    and its coverage and clarity, and so the codebase's, read not
    measured.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import coverage as _coverage
from . import overall as _overall
from .measurement import (
    Claim,
    Clarity,
    ConstantDependency,
    Dependency,
    FunctionDependency,
    FunctionRow,
    Identity,
    Measurement,
    Population,
    Retirement,
    RULE_UNDER,
    Score,
    Settings,
    Transition,
    in_scope,
)
from .run_evidence import RunEvidence

#: freshness states read as `not current`
_NOT_CURRENT_STATES = ("not current", "locked changed", "lock out of step",
                       "unreadable")

_README_NAMES = ("README.md", "README.rst", "README.txt", "README")

#: the file names of a project's requirements documents, whose headings
#: are the ids a tag resolves to
_TAG_SOURCE_NAMES = ("reqs.md", "policy.md")


def definitions() -> dict[str, str]:
    """Intent:
        The definition tag of coverage, intent and clarity; overall has
        none of its own, being defined by those three.
    """
    from . import intent
    from .clarity import score as clarity
    return {"coverage": _coverage.DEFINITION, "intent": intent.DEFINITION,
            "clarity": clarity.DEFINITION}


def tree_digest(files: Mapping[str, bytes]) -> str:
    """Intent:
        `sha256:<hex>` over the files, each its `/`-separated relative
        path, its length and its bytes, in path order.
    """
    h = hashlib.sha256()
    for path in sorted(files):
        data = files[path]
        h.update(path.encode())
        h.update(b"\0")
        h.update(str(len(data)).encode())
        h.update(b"\0")
        h.update(data)
    return "sha256:" + h.hexdigest()


# --- population ----------------------------------------------------------

_NOT_SOURCE = frozenset({"tests", "test", "docs", "doc", "build", "dist",
                         "examples", "benchmarks", "setup", "conftest",
                         "noxfile"})


def _under(path: str | None, root: str) -> bool:
    """Intent:
        Whether the file `path` lies under the directory `root`.
    """
    if not path:
        return False
    real, top = os.path.realpath(path), os.path.realpath(root)
    return real == top or real.startswith(top + os.sep)


def _in_project(key: str, fn: Any, root: str) -> bool:
    """Intent:
        Whether `key` is the project's own: its live function's source
        file lies under `root`; with no live function, its top-level
        module is a file or package under `root` or `root/src`.
    """
    import inspect
    if fn is not None:
        try:
            return _under(inspect.getsourcefile(inspect.unwrap(fn)), root)
        except (TypeError, ValueError):
            return False
    top = key.split(".", 1)[0]
    return any(os.path.exists(os.path.join(base, top + suffix))
               for base in (root, os.path.join(root, "src"))
               for suffix in (".py", os.sep + "__init__.py"))


def _project_modules(root: str) -> list[str]:
    """Intent:
        The top-level modules and packages of the project at `root`
        (under `root/src` when it has one): each `.py` file and each
        directory holding an `__init__.py`, leaving out tests, docs,
        build output, private and hidden names.
    """
    src = os.path.join(root, "src")
    base = src if os.path.isdir(src) else root
    out = []
    for name in sorted(os.listdir(base)):
        stem = name[:-3] if name.endswith(".py") else name
        if (stem in _NOT_SOURCE or stem.startswith(("_", ".", "test_"))
                or not stem.isidentifier()):
            continue
        path = os.path.join(base, name)
        if name.endswith(".py") and os.path.isfile(path):
            out.append(stem)
        elif os.path.isfile(os.path.join(path, "__init__.py")):
            out.append(stem)
    return out


@contextlib.contextmanager
def _source_on_path(root: str):
    """Intent:
        `root`, and `root/src` when it is a directory, on `sys.path` for
        the duration, as `targets._root_on_path` puts each.
    """
    from ..targets import _root_on_path
    src = os.path.join(root, "src")
    with _root_on_path(root):
        if os.path.isdir(src):
            with _root_on_path(src):
                yield
        else:
            yield


def _import_error(exc: BaseException) -> str:
    """Intent:
        `"ExcType: message"` for the error a module raised on import:
        the cause a discovery error wraps, else the error itself.
    """
    cause = exc.__cause__ or exc
    return f"{type(cause).__name__}: {cause}"


def _population(targets: Sequence[str] | None, root: str,
                failed: dict[str, str] | None = None) -> dict[str, Any]:
    """Intent:
        `{key: fn}`: every function defined under `targets`, a package
        target walked into its submodules (`audit.discover`); with none,
        every function defined under `root`: each key the declared and
        verified stores hold that resolves to a live function defined
        under `root`, and every function defined in the project's
        modules (`_project_modules`), claimed or not; imported with
        `root`, and `root/src` when it exists, on `sys.path`
        (`_source_on_path`). Each module of the project that fails to
        import, a submodule of a package included, is added to `failed`
        with its error (`_import_error`).
    """
    failed = {} if failed is None else failed
    if targets:
        from ..audit import discover
        walked: list[tuple[str, str]] = []
        with _source_on_path(root):
            found = dict(discover(list(targets), walked))
        failed.update(dict(walked))
        return found
    from ..conjecture import _resolve_func_ref
    from ..spec import load_declared, load_verified
    keys = sorted(set(load_declared(root)) | set(load_verified(root)))
    out = {}
    with _source_on_path(root):
        for key in keys:
            fn = _resolve_func_ref(key)
            if fn is not None:
                out[key] = fn
        out = {k: f for k, f in out.items() if _in_project(k, f, root)}
        from ..audit import discover
        for module in _project_modules(root):
            skipped: list[tuple[str, str]] = []
            try:
                found = discover([module], skipped)
            except Exception as exc:
                failed[module] = _import_error(exc)
                continue
            failed.update(dict(skipped))
            for k, f in found.items():
                if _in_project(k, f, root):
                    out.setdefault(k, f)
    return out


def _rule(targets: Sequence[str] | None) -> str:
    """Intent:
        The population rule in plain words.
    """
    if targets:
        return RULE_UNDER + ", ".join(targets)  # :draft
    return "every function defined under the root"  # :draft


# --- sources -------------------------------------------------------------


def _relative(path: str, root: str) -> str:
    """Intent:
        `path` relative to `root`, `/`-separated.
    """
    return os.path.relpath(os.path.realpath(path),
                           os.path.realpath(root)).replace(os.sep, "/")


def _module_files(population: Mapping[str, Any]) -> dict[str, str]:
    """Intent:
        Each module the population's functions live in, and each package
        holding one, mapped to its source file: the file of the function
        a decorator wraps, not the decorator's.
    """
    import inspect
    import sys
    out: dict[str, str] = {}
    for fn in population.values():
        module = getattr(fn, "__module__", None)
        try:
            path = inspect.getsourcefile(inspect.unwrap(fn))
        except (TypeError, ValueError):
            path = None
        if not module or not path:
            continue
        out.setdefault(module, path)
        parts = module.split(".")
        for i in range(1, len(parts)):
            pkg = ".".join(parts[:i])
            init = getattr(sys.modules.get(pkg), "__file__", None)
            if init and init.endswith("__init__.py"):
                out.setdefault(pkg, init)
    return out


def _static_file(root: str, key: str) -> tuple[str, str] | None:
    """Intent:
        `(path, qualname)` for a key whose module source lies under
        `root` (or `root/src`), found by its dotted name without
        importing it; None when no such file exists.
    """
    parts = key.split(".")
    for base in (root, os.path.join(root, "src")):
        for i in range(len(parts) - 1, 0, -1):
            stem = os.path.join(base, *parts[:i])
            for path in (stem + ".py", os.path.join(stem, "__init__.py")):
                if os.path.isfile(path):
                    return path, ".".join(parts[i:])
    return None


def _static_form(root: str, key: str) -> str | None:
    """Intent:
        The form of the function `key` read from its module's source
        without importing it; None when the source is not found, does
        not parse, or defines no such function.
    """
    import ast

    from ..identity import form_hash
    from .intent import functions_in
    found = _static_file(root, key)
    if found is None:
        return None
    path, qualname = found
    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError, ValueError):
        return None
    for name, node, _method in functions_in(tree):
        if name == qualname:
            return form_hash(node)
    return None


def _readme(root: str) -> str | None:
    """Intent:
        The project's README text, None when it has none.
    """
    for name in _README_NAMES:
        path = os.path.join(root, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                return fh.read()
    return None


def _tag_sources(root: str, modules: Mapping[str, str]) -> list[str]:
    """Intent:
        The text of each of the project's requirements documents: a file
        named in `_TAG_SOURCE_NAMES` at `root` or in the directory of a
        module in `modules` (dotted name to source file), each read once.
    """
    dirs = {os.path.realpath(root)} | {
        os.path.dirname(os.path.realpath(p)) for p in modules.values()}
    out = []
    for d in sorted(dirs):
        for name in _TAG_SOURCE_NAMES:
            path = os.path.join(d, name)
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as fh:
                    out.append(fh.read())
    return out


def _intent_figures(modules: Mapping[str, str], readme: str | None,
                    tag_sources: Sequence[str] = ()
                    ) -> dict[str, float | None]:
    """Intent:
        Each function's intent figure in `modules` (dotted name to
        source file), keyed `module.qualname`, its tags resolved against
        the documents in `tag_sources`.
    """
    from . import intent
    files = {}
    for module, path in modules.items():
        tail = "/__init__.py" if path.endswith("__init__.py") else ".py"
        with open(path, encoding="utf-8", errors="replace") as fh:
            files[module.replace(".", "/") + tail] = fh.read()
    codebase = intent.score_codebase(files, readme=readme,
                                     tag_sources=tag_sources)
    return {f"{p.module}.{p.qualname}": p.figure for p in codebase.functions}


# --- claims --------------------------------------------------------------


def _volunteered(meta: Mapping, note: str) -> bool:
    """Intent:
        Whether mathema conjectured the claim itself: its surface is
        `mathema`, or its note says so.
    """
    return meta.get("mathema.surface") == "mathema" or note.startswith(
        "conjectured by mathema")


def _refutation(meta: Mapping) -> str | None:
    """Intent:
        A claim's refutation mark: `not reproduced` when no run
        reproduced its witness, `corroborated` when one did, else None.
    """
    if meta.get("mathema.not_reproduced"):
        return "not reproduced"
    if meta.get("mathema.reproduced_in"):
        return "corroborated"
    return None


def claims_of(rows: Sequence[Mapping] | None, actions: Mapping | None,
              today: str | None) -> tuple[Claim, ...]:
    """Intent:
        A record's claim rows as a measurement's claims: each with the
        meaning verify's gate gives it (its verdict family, or `accepted
        risk`, `suggestion` or `foreign grammar`), its refutation mark,
        and its open transitions on `today` with the action verify's
        lenient gate takes under `actions` (`transitions.load_actions`).
    """
    from ..records import classify_verdict
    from ..transitions import action_for, open_transitions, read_invalidated_verdict
    named = [c for c in rows or () if isinstance(c, Mapping) and c.get("name")]
    suggested = {c["name"] for c in named
                 if _volunteered(c.get("meta") or {}, str(c.get("note") or ""))}
    out = []
    for c in named:
        verdict, meta = read_invalidated_verdict(c.get("verdict") or "",
                                                 dict(c.get("meta") or {}))
        note = str(c.get("note") or "")
        accepted = c.get("accepted") or {}
        family = classify_verdict(verdict)
        moves: tuple[Transition, ...] = ()
        if "mathema.foreign_grammar" in meta:
            meaning = "foreign grammar"
        else:
            if meta.get("mathema.companion_of") in suggested:
                meaning = "suggestion"
            elif _volunteered(meta, note) and not meta.get("mathema.policy"):
                meaning = "suggestion"
            elif verdict == "skipped:unknown_but_accepted":
                meaning = "accepted risk"
            elif (family == "unknown" and accepted.get("as") == "risk"
                  and not accepted.get("stale")):
                meaning = "accepted risk"
            else:
                meaning = family
            moves = tuple(
                Transition(kind=str(t.get("kind") or ""), frm=str(t.get("from") or ""),
                           to=str(t.get("to") or ""), cause=str(t.get("cause") or ""),
                           action=action_for(dict(t), "lenient",
                                             dict(actions) if actions else None))
                for t in open_transitions(meta, today))
        n = c.get("n")
        out.append(Claim(name=str(c["name"]),
                         statement=str(c.get("statement") or c.get("law") or ""),
                         verdict=verdict, route=c.get("route"),
                         n=n if isinstance(n, int) and n else None, meaning=meaning,
                         refutation=_refutation(meta), transitions=moves))
    return tuple(out)


def retirements_of(entry: Mapping | None) -> tuple[Retirement, ...]:
    """Intent:
        Every row of a record's retirement sections, in the order of
        `acceptance.RETIREMENT_SECTIONS` and then of the record, each
        marked accepted when it carries an `accepted` block.
    """
    from ..acceptance import RETIREMENT_SECTIONS
    out = []
    for section in RETIREMENT_SECTIONS:
        for r in (entry or {}).get(section) or ():
            if isinstance(r, Mapping):
                out.append(Retirement(section=section, name=str(r.get("name") or ""),
                                      accepted=isinstance(r.get("accepted"), Mapping)))
    return tuple(out)


def _probes(rows: Sequence[Mapping] | None) -> list:
    """Intent:
        A record's claim rows that state a law, as the engine's rows
        (`records.Probe`), for clarity to read.
    """
    from ..records import Probe
    out = []
    for c in rows or ():
        if not isinstance(c, Mapping) or not c.get("name"):
            continue
        statement = c.get("statement") or c.get("law")
        if not statement:
            continue
        meta = dict(c.get("meta") or {})
        out.append(Probe(name=str(c["name"]), statement=str(statement),
                         verdict=str(c.get("verdict") or ""), n=c.get("n") or 0,
                         counterexample=c.get("counterexample"), note=c.get("note"),
                         sketch=c.get("sketch"), condition=c.get("condition"),
                         route=c.get("route"), meta=meta, domain=c.get("domain"),
                         grammar=c.get("grammar"), tolerance=c.get("tolerance"),
                         stratum=meta.get("mathema.stratum")))
    return out


# --- dependencies --------------------------------------------------------


def dependencies_of(entries: Sequence[Mapping] | None) -> tuple[Dependency, ...]:
    """Intent:
        The functions (and classes) with a form and the module constants
        among dependency entries (`inventory.function_dependencies`, or
        a record's `dependencies`), in their order.
    """
    from ..identity import namespaced_form
    out: list[Dependency] = []
    for d in entries or ():
        if not isinstance(d, Mapping):
            continue
        if d.get("kind") == "constant":
            out.append(ConstantDependency(name=str(d.get("name")), value=d.get("value")))
        elif d.get("key") and isinstance(d.get("form"), str):
            out.append(FunctionDependency(key=str(d["key"]),
                                          form=namespaced_form(d["form"]) or ""))
    return tuple(out)


# --- freshness -----------------------------------------------------------


def _state(found) -> tuple[str, tuple[str, ...], str | None]:
    """Intent:
        `(state, why, reason)` of a row from its freshness
        (`_freshness.RecordFreshness`, None for a key with no record).
    """
    if found is None:
        return "unrecorded", (), None
    if found.state == "current":
        return "current", (), None
    if found.state in _NOT_CURRENT_STATES:
        why = tuple(found.triggers) or ((found.why,) if found.why else ())
        if found.state != "not current":
            why = (found.state, *why)
        return "not current", why, found.detail or None
    if found.state == "unrecorded":
        return "unrecorded", (), found.detail or None
    return found.state, (), found.detail or None


def verify_failures(rows) -> dict[str, str]:
    """Intent:
        The keys of verify's per-key rows (`VerifyResult.keys`) whose
        check hit an internal error (why `internal-error`), each mapped
        to the problems verify reported for it, joined.
    """
    out: dict[str, str] = {}
    for r in rows or ():
        if r.get("why") == "internal-error":
            out[r["key"]] = ("; ".join(r.get("problems") or ())
                             or "verify hit an internal error")  # :draft
    return out


# --- scoring -------------------------------------------------------------


@dataclass(frozen=True)
class _EvidenceFreshness:
    """Intent:
        The freshness of coverage read from run evidence: its lines
        describe every file, as the run's own stamp says.
    """
    method: str = "run evidence"

    def is_stale(self, path: str) -> bool:
        """No file is stale."""
        return False


CAPPED_REASON = "stopped at the wall-clock cap"  # :draft
"""The words opening the reason of a function's clarity whose reading
stopped at a wall-clock cap."""

CONTRADICTED_REASON = "contradictory evidence on"  # :draft
"""The words opening the reason of a function's clarity whose evidence
on some group ruled out every answer; the groups follow."""

RAISED_REASON = "clarity raised"  # :draft
"""The words opening the reason of a function's clarity whose reading
raised; the exception's type follows."""

NO_QUESTION_REASON = "the function poses no question"  # :draft
"""The reason of a function's clarity when it poses no question."""

#: the opening of each reason a function's clarity is not measured for,
#: with the words a codebase figure counts it under
_LEFT_OUT = ((CAPPED_REASON, "capped"),
             (CONTRADICTED_REASON, "with contradictory evidence"),
             (RAISED_REASON, "where the reading raised"),
             (NO_QUESTION_REASON, "posing no question"))  # :draft


def _clarity(fn, rows) -> tuple[Score, Clarity | None, bool]:
    """Intent:
        A function's clarity score and profile, posed and read with the
        engine and its record's claim rows, and whether the engine
        returned without raising. A reading in which a step stopped at
        a wall-clock cap, or any wall-clock cap fired, the engine's inner
        caps included, is not measured, its reason naming the steps or
        counting the caps,
        and so is one whose evidence on some group ruled out every
        answer, its reason naming the groups; its profile is kept.
    """
    from .clarity import score as clarity
    from .clarity.score import ASPECTS
    try:
        fs = clarity.score_function(fn, claims=_probes(rows))
    except Exception as exc:
        return (Score(None, "not measured", f"{RAISED_REASON} {type(exc).__name__}"),
                None, False)
    aspects = {a: {"posed": f.posed, "settled": f.settled}
               for a, f in fs.aspects if a in ASPECTS}
    profile = Clarity(posed=fs.posed, settled=fs.settled, aspects=aspects)
    if fs.posed <= 0.0:
        return Score(None, "not measured", NO_QUESTION_REASON), profile, True
    steps = list(fs.capped)
    if fs.caps_fired and not steps:
        steps = [f"{fs.caps_fired} cap{'s' if fs.caps_fired != 1 else ''} "
                 f"inside the engine"]  # :draft
    if steps:
        return (Score(None, "not measured",
                      f"{CAPPED_REASON}: {', '.join(steps)}"), profile, True)
    if fs.contradicted:
        return (Score(None, "not measured",
                      f"{CONTRADICTED_REASON} {', '.join(fs.contradicted)}"),
                profile, True)
    return Score(fs.settled / fs.posed, "measured"), profile, True


def clarity_budget() -> dict[str, Any]:
    """Intent:
        The budget each function's clarity reading runs under: the meter
        (the wall clock), the seconds of each step's cap
        (`clarity.evidence.CHECK_SECONDS`) and of the whole reading
        (`BUDGET_STEPS` caps).
    """
    from .clarity.evidence import BUDGET_STEPS, CHECK_SECONDS
    return {"meter": "wall clock", "step cap seconds": CHECK_SECONDS,
            "budget seconds": BUDGET_STEPS * CHECK_SECONDS}  # :draft


def _left_out(score: Score) -> str | None:
    """Intent:
        Why the codebase's clarity leaves out a function whose clarity
        is not measured: `"capped"` when its reading stopped at a
        wall-clock cap, `"with contradictory evidence"` when its
        evidence on some group ruled out every answer, `"where the
        reading raised"`, `"posing no question"`, and `"not measured
        otherwise"` for any other reason; None when its clarity is not
        `not measured`.
    """
    if score.state != "not measured":
        return None
    for opening, said in _LEFT_OUT:
        if (score.reason or "").startswith(opening):
            return said
    return "not measured otherwise"  # :draft


def _is_capped(score: Score) -> bool:
    """Whether a function's clarity is not measured because its reading
    stopped at a wall-clock cap."""
    return score.state == "not measured" and (score.reason or "").startswith(CAPPED_REASON)


@dataclass(frozen=True)
class _ClarityCache:
    """Intent:
        The clarity cache of one measurement: the project `root` it is
        stored under, the environment digest every entry shares, and the
        reach of the measurement's functions (`_badges_cache.Reach`),
        and whether results the engine gives are stored (`write`).
    """
    root: str
    env: str
    reach: Any
    write: bool = True


def _cached_clarity(key: str, fn, rows, cache: _ClarityCache | None
                    ) -> tuple[Score, Clarity | None]:
    """Intent:
        A function's clarity score and profile: the cached ones when an
        entry is stored under its digest (`clarity_cache`), else the
        engine's, stored when the cache is written, the engine returned
        without raising, no wall-clock cap fired meanwhile and no step
        of the reading stopped (`_is_capped`). With no cache, the
        engine's.
    """
    if cache is None:
        return _clarity(fn, rows)[:2]
    from .._timeout import _WallClockExpired
    from . import clarity_cache
    try:
        digest = clarity_cache.function_digest(
            cache.env, cache.reach.digest(cache.env, key, fn), rows)
    except Exception:
        return _clarity(fn, rows)[:2]
    hit = clarity_cache.read(cache.root, digest)
    if hit is not None:
        return hit
    fired = _WallClockExpired.fired
    score, profile, ok = _clarity(fn, rows)
    if cache.write and ok and _WallClockExpired.fired == fired \
            and not _is_capped(score):
        clarity_cache.write(cache.root, digest, score, profile)
    return score, profile


def _codebase(states: Sequence[str], measured: Callable[[], Score],
              budget_reason: str | None) -> Score:
    """Intent:
        A codebase score: not current when a counted function's score
        is not current, not measured when the budget ran out before a
        counted function was scored, else `measured()`.
    """
    if "not current" in states:
        return Score(None, "not current")
    if budget_reason is not None:
        return Score(None, "not measured", budget_reason)
    return measured()


def measure(root: str = ".", evidence: RunEvidence | None = None, *,
            ignore_current: bool = False, targets: Sequence[str] | None = None,
            budget: float | None = None,
            clean_commit: Callable[[str], str | None] | None = None,
            cache: bool = True) -> Measurement:
    """Intent:
        The measurement of the project at `root`, over the functions
        under `targets` (every function under `root` when None); see the
        module notes. `evidence` is the run evidence whose coverage is
        read in place of the project's coverage report; its coverage is
        not read when its stamp names another tree. `ignore_current`
        reads the stores as they are and checks nothing. `budget` is the
        seconds the measurement may take. `clean_commit(root)` gives the
        commit the tree is, or None when the tree is not a clean commit;
        with no `clean_commit` the commit is None. `cache` reads and
        writes the per-function clarity cache (`clarity_cache`); False
        neither reads nor writes it.
    """
    import warnings
    from datetime import date

    from .. import __version__
    from .._freshness import read_freshness
    from .._run_scope import run_scope
    from ..analysis import StateDependenceWarning

    start = time.monotonic()
    root = os.path.abspath(root)
    with warnings.catch_warnings(), _source_on_path(root):
        warnings.simplefilter("ignore", StateDependenceWarning)
        unimported: dict[str, str] = {}
        population = _population(targets, root, unimported)
        found = read_freshness(root)
        failed: dict[str, str] = {}
        if not ignore_current:
            stale = sorted(k for k, f in found.items()
                           if in_scope(k, targets)
                           and f.state in ("not current", "unrecorded"))
            if stale:
                from ..verify import verify_project
                failed = verify_failures(verify_project(root, only=stale).keys)
                found = read_freshness(root)
        with run_scope():
            return _measure(root, evidence, targets, budget, clean_commit,
                            population, found, start, __version__,
                            date.today().isoformat(), cache,
                            write_cache=not ignore_current, failed=failed,
                            unimported=unimported)


def _measure(root, evidence, targets, budget, clean_commit, population, found,
             start, version, today, cache=True, *,
             write_cache=True, failed=None, unimported=None) -> Measurement:
    """Intent:
        `measure` once the population and its freshness are read, inside
        its run scope; `write_cache` False reads the clarity cache
        without writing it, and `failed` maps each key verify failed on
        to verify's error, and `unimported` each module of the project
        that failed to import to its error, listed in the population
        under `could not import`.
    """
    failed = failed or {}
    from .. import analyze
    from ..identity import sig_hash
    from ..inventory import (coverage_freshness, function_dependencies,
                             read_test_coverage, suggest_coverage_command)
    from ..spec import load_declared, load_verified
    from ..transitions import load_actions
    from . import intent

    keys = sorted(set(population) | {
        k for k in found if in_scope(k, targets)
        and (targets or k in population or _in_project(k, None, root))})
    verified, declared = load_verified(root), load_declared(root)
    actions = load_actions(root)
    modules = _module_files(population)
    sources: dict[str, bytes] = {}
    for path in set(modules.values()) | {
            f[0] for k in keys if k not in population
            and (f := _static_file(root, k)) is not None}:
        with open(path, "rb") as fh:
            sources[_relative(path, root)] = fh.read()
    tree = tree_digest(sources)
    figures = _intent_figures(modules, _readme(root),
                              _tag_sources(root, modules))

    command = suggest_coverage_command(root)
    missing = None
    if evidence is not None and (evidence.stamp.tree in (None, tree)):
        coverage_data, freshness, report = (evidence.executed(root),
                                            _EvidenceFreshness(), True)
    elif evidence is not None:
        coverage_data, freshness, report = None, _EvidenceFreshness(), False
        missing = (f"the run evidence is of another tree ({evidence.stamp.tree}), "
                   f"not this one ({tree})")  # :draft
        command = None
    else:
        freshness = coverage_freshness(root)
        report = freshness.method is not None
        coverage_data = read_test_coverage(root) if report else None
    clarity_cache = None
    if cache:
        from .._badges_cache import Reach
        from ..compendium import load_library_claims
        from .clarity_cache import environment
        clarity_cache = _ClarityCache(
            root, environment(root, frozenset(load_library_claims(root))),
            Reach(root, verified, declared), write=write_cache)
    deadline = start + budget if budget is not None else None
    out_of_time = (f"the measurement budget of {budget:g} s ran out"  # :draft
                   if budget is not None else None)

    rows: dict[str, FunctionRow] = {}
    counted_lines: list[_coverage.Lines] = []
    coverage_states: list[str] = []
    clarity_states: list[str] = []
    profiles: list[Clarity] = []
    left_out: list[str] = []
    coverage_left_out: list[str] = []
    intent_values: list[float] = []
    ran_out = False
    for key in keys:
        state, why, reason = _state(found.get(key))
        entry = (verified.get(key) or {}).get("entry") or {}
        record_rows = entry.get("claims") or []
        claims = claims_of(record_rows, actions, today)
        retired = retirements_of(entry)
        fn = population.get(key)
        if fn is None:
            if state in ("current", "unrecorded"):
                state, reason = "unresolvable", reason or "no live function"
            said = Score(None, "not measured", f"the function {state}")
            left_out.append(state)
            coverage_left_out.append(state)
            rows[key] = FunctionRow(
                form=_static_form(root, key) or (entry.get("identity") or {}).get("form")
                or "",
                sig=(entry.get("identity") or {}).get("sig"),
                depends=dependencies_of(entry.get("dependencies")),
                state=state, why=why, reason=reason, claims=claims,
                scores={"coverage": said, "intent": said, "clarity": said},
                retired=retired, verify_failed=failed.get(key))
            continue
        facts = analyze(fn)
        scores: dict[str, Score] = {}
        figure = figures.get(key)
        scores["intent"] = (Score(figure, "measured") if figure is not None else
                            Score(None, "not measured", "no item of intent applies"))
        if figure is not None:
            intent_values.append(figure)
        profile = None
        if state == "not current":
            scores["coverage"] = scores["clarity"] = Score(None, "not current")
            coverage_states.append("not current")
            clarity_states.append("not current")
        elif deadline is not None and time.monotonic() > deadline:
            ran_out = True
            scores["coverage"] = scores["clarity"] = Score(None, "not measured",
                                                           out_of_time)
        else:
            lines, capped = _coverage.lines_of(
                fn, root=root, coverage_data=coverage_data, freshness=freshness,
                declared=declared, verified=verified)
            if capped:
                scores["coverage"] = Score(
                    None, "not measured",
                    "the coverage step stopped at the wall-clock cap")  # :draft
                coverage_left_out.append("capped")
            else:
                scores["coverage"] = _coverage.function_coverage(
                    lines, report=report, command=command, missing=missing).score()
                if lines.statements:
                    counted_lines.append(lines)
                else:
                    coverage_left_out.append("with no statement line")  # :draft
            scores["clarity"], profile = _cached_clarity(key, fn, record_rows,
                                                         clarity_cache)
            why_left_out = _left_out(scores["clarity"])
            if why_left_out is not None:
                left_out.append(why_left_out)
            elif scores["clarity"].state == "measured" \
                    and profile is not None and profile.posed > 0.0:
                profiles.append(profile)
        rows[key] = FunctionRow(
            form=facts.form, sig=sig_hash(fn),
            depends=dependencies_of(function_dependencies(fn, facts)),
            state=state, why=why, reason=reason, claims=claims, scores=scores,
            clarity=profile, retired=retired, verify_failed=failed.get(key))

    budget_reason = out_of_time if ran_out else None
    totals = {
        "coverage": _codebase(coverage_states, lambda: _with_left_out(
            _coverage.codebase_coverage(counted_lines, report=report, command=command,
                                        missing=missing).score(),
            len(counted_lines), coverage_left_out), budget_reason),
        "intent": (Score(sum(intent_values) / len(intent_values), "measured")
                   if intent_values else
                   Score(None, "not measured", "no function has an item of intent")),
        "clarity": _codebase(clarity_states, lambda: _pooled(profiles, left_out),
                             budget_reason),
    }
    totals["overall"] = _overall.overall(totals["coverage"], totals["intent"],
                                         totals["clarity"])
    identity = Identity(
        root=os.path.basename(root), commit=clean_commit(root) if clean_commit else None,
        tree=tree, mathema=version, definitions=definitions(),
        settings={"coverage": Settings(),
                  "intent": Settings.of(intent.DEFAULTS.changes()),
                  "clarity": Settings(), "overall": Settings()},
        evidence=evidence.digest() if evidence is not None else None,
        budget=clarity_budget())
    return Measurement(identity=identity,
                       population=Population(
                           rule=_rule(targets), count=len(rows),
                           targets=tuple(sorted(targets)) if targets else None,
                           excluded=({"could not import": dict(unimported)}
                                     if unimported else {})),
                       scores=totals, functions=rows)


def _pooled(profiles: Sequence[Clarity], left_out: Sequence[str] = ()
            ) -> Score:
    """Intent:
        The codebase's clarity: settled over posed bits summed over the
        functions whose clarity reads measured (`profiles`). With
        functions left out (`left_out`, one reason per function, as
        `_left_out` gives), the reason says how many of the functions
        counted were measured and how many were left out for each
        reason, for example "measured over 41 of 43 functions; 2
        capped".
    """
    posed = sum(p.posed for p in profiles)
    said = _counted(len(profiles), left_out)
    if posed <= 0.0:
        return Score(None, "not measured", said or "no function poses a question")
    return Score(sum(p.settled for p in profiles) / posed, "measured", said)


def _counted(pooled: int, left_out: Sequence[str]) -> str | None:
    """Intent:
        How many functions a codebase figure pooled of those it counts,
        and how many it left out for each reason (`left_out`, one reason
        per function), for example "measured over 41 of 43 functions; 2
        capped"; None when it left none out.
    """
    if not left_out:
        return None
    total = pooled + len(left_out)
    counts = {why: left_out.count(why) for why in dict.fromkeys(left_out)}
    return (f"measured over {pooled} of {total} "
            f"function{'s' if total != 1 else ''}; "
            + ", ".join(f"{n} {why}" for why, n in counts.items()))  # :draft


def _with_left_out(score: Score, pooled: int, left_out: Sequence[str]) -> Score:
    """Intent:
        A codebase `score` pooled over `pooled` functions, its reason
        followed by how many it left out (`_counted`) when it left any;
        with none pooled, the reason is how many it left out alone.
    """
    said = _counted(pooled, left_out)
    if said is None:
        return score
    return Score(score.value, score.state,
                 said if score.reason is None or not pooled
                 else f"{score.reason}; {said}")
