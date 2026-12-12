# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The verification sweep and the one adjudication-outcome gate.

`verify_project` is the library form of `mathema verify`: enumerate
every key the on-disk stores know, re-adjudicate whatever is no longer
fresh, refresh the records, and gate. `gate` is the single policy for
"does this set of adjudicated claims pass": the CLI's check and verify
commands, CI wrappers, and any programmatic caller all apply the same
rules through it.

The gate population is provenance-based: every claim mathema did not
volunteer counts, adopted claims and the built-in structural probes
alike. A suggestion mathema conjectured on its own never gates
(adopting one is the human step that makes it count), and a claim in a
foreign grammar is reported but is another tool's to adjudicate.

(The derive-seam soundness gates, corroboration and the float companion, live
in `gates.py`; this module gates adjudication OUTCOMES, not evidence.)
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

from .identity import namespaced_form, same_form
from .records import claim_row, classify_verdict


def _claim_fields(c) -> tuple[str, str, dict, str]:
    """Intent:
        One accessor over both claim shapes the gate sees: a live
        Probe and a stored claim dict. Returns (name, verdict, meta,
        note).
    """
    if isinstance(c, dict):
        return (c.get("name") or "", c.get("verdict") or "",
                c.get("meta") or {}, str(c.get("note") or ""))
    return (c.name or "", c.verdict or "", c.meta or {}, str(c.note or ""))


def _claim_statement(c) -> str:
    """A claim's statement, from a live Probe or a stored claim dict."""
    if isinstance(c, dict):
        return str(c.get("statement") or "")
    return str(getattr(c, "statement", "") or "")


def _volunteered(meta: dict, note: str) -> bool:
    """Intent:
        True when mathema itself conjectured this claim (a suggestion):
        it surfaces in reports but never gates until a human adopts it.
    """
    return (meta.get("mathema.surface") == "mathema"
            or note.startswith("conjectured by mathema"))


@dataclass
class GateReport:
    """One gate application: the failure lines in `problems` (empty
    means pass), and the population counts every caller renders."""
    problems: list[str] = field(default_factory=list)
    proven: int = 0
    holds: int = 0
    falsified: int = 0
    # the functions invalidated, changed since their record, among
    # those this report covers (set by the sweep, not by the gate)
    invalidated: int = 0
    unknown: int = 0
    owned: int = 0
    skipped: int = 0
    # of the skipped, the claims misspecified as stated
    misspecified: int = 0
    foreign: list = field(default_factory=list)
    # of the proven, the built-in ones mathema adds (dependencies_current)
    builtin_proven: int = 0
    # the unknown claims by name, each with its one-line reason
    unknown_reasons: list = field(default_factory=list)
    skipped_reasons: list = field(default_factory=list)
    # the clauses of the policy rows mathema wrote that do not hold
    unaccounted: list = field(default_factory=list)
    # the clauses of the declared policy rows that are falsified
    policy_problems: list = field(default_factory=list)
    # open transitions on these claims, and the lines the gate warns
    # with rather than failing on
    transitions: int = 0
    warnings: list = field(default_factory=list)
    # the lines for the risk acceptances past their expiry date
    lapsed: list = field(default_factory=list)

    @property
    def refuted(self) -> int:
        """The claims a counterexample stands against: the `refuted`
        stance of the claim-row vocabulary."""
        return self.falsified


#: whether the missing-value policy rows mathema writes are gated and
#: counted as claims: a contradicted default or a raise no claim accounts
#: for is then falsified, and fails as any falsified claim does; off, they
#: are reported beside the counts and the function passes
POLICY_ROWS_GATE = True


def _group_falsified(meta: dict) -> bool:  # :draft
    """Intent:
        Whether a row's claim group (`meta["mathema.claim_group"]`, the
        policy rows that judge a missing value the claim names) holds a
        falsified row.
    """
    return any(isinstance(e, dict) and e.get("verdict") == "falsified"
               for e in (meta or {}).get("mathema.claim_group") or ())


def _group_unknown(meta: dict) -> bool:  # :draft
    """Intent:
        Whether a row's claim group holds an unknown row.
    """
    return any(isinstance(e, dict) and str(e.get("verdict")).split(":", 1)[0] == "unknown"
               for e in (meta or {}).get("mathema.claim_group") or ())


def _unaccounted_text(report) -> str:
    """One clause per policy row mathema wrote that does not hold:
    `; missing[x]: f drops a missing x (nan in, 1.0 out), the row says
    propagates; change the word or the code`, `; absent[x]: f raised
    TypeError at x = None, and no claim says it may (state
    `absent(f, x) raises(TypeError)`)`, or an empty string."""
    found = getattr(report, "unaccounted", None) or []
    return "".join(f"; {text}" for text in found)


def _policy_clause(name: str, statement: str, pol: dict) -> "str | None":
    """The clause a verify or check line carries for one policy row that
    does not hold, from the row's own meta: the row, what f does, whose
    word it contradicts, and the one next step."""
    import re as _re
    from ._missing_words import options, remedy_statements
    nxt = pol.get("next") or ""
    named = remedy_statements(nxt)
    to_write = named[0] if named else None
    if pol.get("sentence"):
        sentence = pol["sentence"]
        if sentence.startswith("f has no single policy"):
            rows = len(named)
            return (f"{name}: {sentence}" + (f", {rows} rows to state" if rows > 1
                                              else ""))
        if "does not declare it" in sentence:
            return (f"{name}: {sentence}; declare the return type Optional, or return a "
                    f"value")
        tail = ("\n" + options(["handle None in f", f"state: {to_write}"])
                if pol.get("kind") == "absent" and to_write else
                "\n" + options(["change f", f"state: {to_write}"]) if to_write else "")
        return f"{name}: {sentence}{tail}"
    reason = pol.get("reason") or ""
    m = _re.search(r"f (\w+) instead: (.+)$", reason)
    lib = _re.match(r"from (\S+)'s own policy row, which f calls; f (.+?) instead at (.+)$",
                    reason)
    if lib:
        return (f"{name}, {lib.group(1)}'s row says {pol.get('behaviour')} "
                f"{_when_words(pol.get('premise') or '')} and f {lib.group(2)} at "
                f"{lib.group(3)}".replace("  ", " ")
                + ("\n" + options(["change f", f"state: {to_write}"]) if to_write
                   else ""))
    if not m:
        return None
    did, entry = m.group(1), m.group(2)
    kind = pol.get("kind") or "missing"
    param = pol.get("parameter") or "input"
    word = statement.split(") ", 1)[-1] if ") " in statement else pol.get("behaviour")
    whose = ("mathema's default says" if pol.get("source") == "default"
             else "the row says")
    if did == "raises":
        exc = entry.rsplit(", ", 1)[-1].replace("raised ", "")
        slot = _re.match(r"a (\S+) slot in", entry)
        where = (f"at a {slot.group(1)} slot of {param}" if slot
                 else f"at {param} = None" if kind == "absent" else f"at a missing {param}")
        what = f"f raises {exc} {where}"
    else:
        what = (f"f {did} {param} = None ({entry})" if kind == "absent"
                else f"f {did} a missing {param} ({entry})")
    remedy = ("\n" + options(["change f", f"write: {to_write}"]) if to_write
              else "; change the word or the code")
    return f"{name}, {what} where {whose} {word}{remedy}"


def _when_words(premise: str) -> str:
    if premise.endswith(">= 1"):
        return "when values remain"
    if premise.endswith("== 0"):
        return "when every slot is missing"
    return ""


def summary_counts(counts) -> str:
    """Intent:
        The counts part of a one-line summary, each named by the verdict
        it counts: proven, holds and falsified always, the rarer states
        only when present. Takes a `GateReport` or a mapping carrying
        the same names (`accepted_risk` for the owned unknowns).
    """
    get = ((lambda k: counts.get(k, 0)) if isinstance(counts, dict)
           else (lambda k: getattr(counts, "owned" if k == "accepted_risk"
                                   else k)))
    builtin = (counts.get("builtin_proven", 0) if isinstance(counts, dict)
               else getattr(counts, "builtin_proven", 0))
    proven = f"{get('proven')} proven"
    if builtin and get("proven") > builtin:
        mine = get("proven") - builtin
        proven += (f" ({mine} claim{'s' if mine != 1 else ''}, {builtin} "
                   f"built-in)")
    parts = [proven, f"{get('holds')} holds", f"{get('falsified')} falsified"]
    # a claim mathema could not run reads as unknown, with its reason
    # in the problems, and the count keeps the two together; a claim
    # misspecified as stated reads as misspecified
    for key, word in (("unknown", "unknown"),
                      ("misspecified", "misspecified"),
                      ("accepted_risk", "accepted risk")):
        n = get(key) + (get("skipped") - get("misspecified")
                        if key == "unknown" else 0)
        if n:
            parts.append(f"{n} {word}")
    return ", ".join(parts)


def _record_has_unreadable_claim(entry: dict) -> bool:
    """Intent:
        Whether any claim stored in a verified record fails to parse
        under the current grammar, which is what makes rebuilding that
        record the remedy rather than correcting an authoring surface.
    """
    from .conjecture import InvalidConjecture, claim

    for c in (entry or {}).get("claims") or []:
        statement = c.get("statement")
        if not statement:
            continue
        try:
            claim(statement)
        except InvalidConjecture:
            return True
    return False


def _carry_recorded_verdicts(probes, path: str, key: str) -> None:
    """Intent:
        Give each probe what its record now stores beside the fresh
        verdict: the verdict before it and the transitions it carries
        (`mathema.transitions`), so the gate acts on them.

    Notes:
        The accepted level of a trusted row the sweep could not settle
        (`mathema.trusted_unsettled`) or settled only more weakly
        (`mathema.strongest_evidence`, with the row's note), with that
        marker; every other verdict is already the probe's own.
    """
    import yaml

    from .spec import _SAFE_LOADER
    try:
        with open(path, encoding="utf-8") as fh:
            entry = (yaml.load(fh, Loader=_SAFE_LOADER)
                     or {}).get(key) or {}
    except OSError:
        return
    stored = {c.get("name"): c.get("verdict")
              for c in entry.get("claims") or []}
    trusted = {c.get("name"): c for c in entry.get("claims") or []
               if {"mathema.trusted_unsettled", "mathema.strongest_evidence"}
               & set(c.get("meta") or {})}
    rows = {c.get("name"): c for c in entry.get("claims") or []}
    for p in probes:
        history = {k: v for k, v in (rows.get(p.name, {}).get("meta") or {}).items()
                   if k in ("mathema.previous_verdict", "mathema.transitions")}
        if history:
            p.meta = {**(p.meta or {}), **history}
        if p.name in trusted:
            row = trusted[p.name]
            p.verdict = stored[p.name]
            p.meta = {**(p.meta or {}), **{
                k: v for k, v in (row.get("meta") or {}).items()
                if k in ("mathema.trusted_unsettled",
                         "mathema.strongest_evidence")}}
            if "mathema.strongest_evidence" in (row.get("meta") or {}):
                p.note = row.get("note") or p.note


#: the short name a summary line gives a falsified gate claim
_GATE_LABELS = {"is_missing_safe": "gate", "is_absent_safe": "gate",
                "is_empty_safe": "empty"}


def _dependency_keys(deps) -> set:
    """Intent:
        The function and class keys a dependency list names, each with
        the keys of its reach.
    """
    return {(d.get("key"), tuple(sorted(r.get("key") or "" for r in
                                         d.get("reaches") or [])))
            for d in deps or [] if d.get("kind") in ("function", "class")}


#: the meta fields a `dependencies_current` line states its chain in,
#: replaced together on each write
_CHAIN_FIELDS = ("mathema.chain_state", "mathema.chain_unrecorded",
                 "mathema.chain_invalidated", "mathema.chain_roots")


def _with_chain_fields(stored: "dict | None", now: "dict | None") -> dict:
    """Intent:
        A `dependencies_current` line's stored meta with its chain fields
        (`_CHAIN_FIELDS`) replaced by the ones read now, a field the
        reading now leaves out dropped, every other field kept.
    """
    kept = {k: v for k, v in (stored or {}).items() if k not in _CHAIN_FIELDS}
    return {**kept, **(now or {})}


def _explains_a_chain_move(triggers: list) -> bool:
    """Intent:
        Whether a function's own triggers account for its chain line
        moving: its own code, or a callee, changed.
    """
    from .transitions import OWN_TRIGGERS
    return any(t in OWN_TRIGGERS or t in ("dependency", "newly-read")
               for t in triggers)


def _object_at(key: str):
    """The function or class a dotted dependency key names in a loaded
    module, or None."""
    import sys
    parts = key.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module = sys.modules.get(".".join(parts[:cut]))
        if module is None:
            continue
        obj = module
        for part in parts[cut:]:
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj
    return None


#: the most functions `_with_reached_constants` reads for one function
_REACHED_CAP = 500


def _with_reached_constants(fn, deps: "list | None") -> "list | None":
    """Intent:
        `deps` with an entry for each module-level number constant a
        project function `fn` reaches reads (`{"name": "<module>.<NAME>",
        "kind": "constant", "value": ..., "via": <callee key>}`),
        followed through every function and method those callees call:
        a constant changed under an unchanged callee changes what `fn`
        computes, and the freshness check compares it by value.
    """
    import inspect

    from ._examine import _INSTALLED, _library_file
    from .inventory import _dependencies
    if deps is None:
        return deps
    own = {d.get("name") for d in deps if d.get("kind") == "constant"}
    found: dict = {}
    seen = {getattr(fn, "__module__", "") + "." + getattr(fn, "__qualname__", "")}
    todo = [d.get("key") for d in deps
            if d.get("kind") == "function" and d.get("key")]
    while todo and len(seen) < _REACHED_CAP:
        key = todo.pop(0)
        if key in seen:
            continue
        seen.add(key)
        obj = _object_at(key)
        code = getattr(obj, "__code__", None)
        if not inspect.isfunction(obj) or code is None or \
                _library_file(code.co_filename, _INSTALLED):
            continue
        try:
            reached = _dependencies(obj, None, chains=False)
        except Exception:
            continue
        module = getattr(obj, "__module__", "") or ""
        for d in reached:
            if d.get("kind") == "constant":
                name = f"{module}.{d.get('name')}"
                if name not in found and not (
                        module == getattr(fn, "__module__", None)
                        and d.get("name") in own):
                    found[name] = {"name": name, "kind": "constant",
                                   "value": d.get("value"), "via": key}
            elif d.get("kind") == "function" and d.get("key"):
                todo.append(d["key"])
    return [*deps, *(found[n] for n in sorted(found))]


def _only_newly_read(entry: dict, fn, facts) -> bool:
    """Intent:
        Whether a record `entry` was written before calls through a
        receiver were read (it does not carry
        `inventory.RECEIVER_READING`) and the dependencies it stores are
        exactly the ones that reading gives for `fn` now
        (`inventory.dependencies_as_read_before`): every difference from
        the dependencies read now is one this release reads for the
        first time, and nothing stored was dropped or replaced.
    """
    from .inventory import RECEIVER_READING, dependencies_as_read_before
    if (entry.get("meta") or {}).get(RECEIVER_READING):
        return False
    stored = entry.get("dependencies")
    try:
        before = dependencies_as_read_before(fn, facts)
    except Exception:
        return False
    return _dependency_keys(stored) == _dependency_keys(before)


def _dependencies_read_now(entry: dict, deps_now) -> bool:
    """Intent:
        Write, in place, the dependencies read now into a fresh record
        `entry` whose stored ones name other functions, classes or
        reaches, called only for a record from a release that read fewer
        of them (`_only_newly_read`), and say whether it did. Its claims are not run again: nothing it
        stored has moved, and the dependencies first listed are the
        forms a later change is compared against.
    """
    if deps_now is None or _dependency_keys(entry.get("dependencies")) \
            == _dependency_keys(deps_now):
        return False
    from .inventory import RECEIVER_READING
    entry["dependencies"] = list(deps_now)
    entry.setdefault("meta", {})[RECEIVER_READING] = True
    return True


def gate(claims, *, strict: bool,
         accepted_risk: frozenset = frozenset(),
         unresolved=(), key: "str | None" = None,
         transition_actions: "dict | None" = None,
         lapsed_risk: "dict | None" = None,
         today: "str | None" = None) -> GateReport:
    """Apply the one gate policy to a set of adjudicated claims (live
    Probes or stored claim dicts, mixed freely).

    Rules: a falsified claim fails in every mode; an unknown or
    skipped claim whose name is in `accepted_risk` is `owned`, and
    passes in every mode, counted in the summary as accepted risk; an
    unknown claim nobody accepted fails in every mode; strict
    additionally fails a skipped claim nobody accepted; an unresolved
    global name fails in every mode. A claim whose fall to unknown or
    skipped carries a risk sign-off (`transitions.risk_signed`), and
    one stored as `skipped:unknown_but_accepted`, is accepted risk
    too. A risk acceptance that has lapsed on `today` (the current
    date when None) accepts nothing: a claim named in `lapsed_risk`
    (name to expiry date), or a stored claim dict whose own acceptance
    has lapsed, is as if it had never been accepted, its line naming
    the date and the command that accepts it again. An unknown one,
    and one stored as `skipped:unknown_but_accepted`, fails in every
    mode; a skipped one fails strict and, in lenient mode, passes with
    the line as a warning. A lapsed risk
    sign-off is an open transition again. Each open
    transition fails, warns or passes by its kind and the mode
    (`transition_actions`, `transitions.DEFAULT_ACTIONS` when None), a
    supported claim fallen to unknown or skipped failing in both modes
    until a person accepts the risk (`transitions.action_for`). A
    claim a record written before 0.6.5 stores as `invalidated` is read
    as the verdict it fell to, with the regression as an open
    transition (`transitions.read_invalidated_verdict`).
    Suggestions mathema volunteered and foreign-grammar claims never
    gate (foreign ones are collected on the report for the caller to
    surface).
    """
    r = GateReport()
    gate_fails: list = []
    claims = list(claims)
    # a line under a claim mathema suggested is part of the suggestion
    suggested = {_claim_fields(c)[0] for c in claims
                 if _volunteered(_claim_fields(c)[2], _claim_fields(c)[3])}
    from .transitions import (action_for, describe, lapsed,
                              needs_risk_signoff, open_transitions,
                              read_invalidated_verdict, risk_signed)
    mode = "strict" if strict else "lenient"
    today = today or _today()
    lapsed_risk = dict(lapsed_risk or {})
    for c in claims:
        name, verdict, meta, note = _claim_fields(c)
        verdict, meta = read_invalidated_verdict(verdict, meta)
        if "mathema.foreign_grammar" in meta:
            r.foreign.append(c)
            continue
        for t in open_transitions(meta, today):
            action = action_for(t, mode, transition_actions)
            if action == "pass":
                continue
            r.transitions += 1
            verb = (f"accept the risk at {t.get('from')}"
                    if needs_risk_signoff(t) else "acknowledge it")
            line = (f"{name} {describe(t)}; to {verb}, run: mathema "
                    f"accept {key or 'KEY'} {name} --transition")
            if t.get("acknowledged"):
                # a risk sign-off past its expiry date
                line = (f"{name} accepted risk at {t.get('from')} expired "
                        f"on {t['acknowledged'].get('expires')}; to accept "
                        f"it again, run: mathema accept {key or 'KEY'} "
                        f"{name} --transition")
            (r.problems if action == "fail" else r.warnings).append(line)
        statement = _claim_statement(c)
        label = next((lab for rel, lab in _GATE_LABELS.items()
                      if statement.startswith(rel + "(")), None)
        parent = meta.get("mathema.companion_of")
        if parent is not None and parent in suggested:
            continue
        if label and classify_verdict(verdict) == "falsified":
            reason = ((meta.get("mathema.gate") or {}).get("reason")
                      or (c.get("counterexample") if isinstance(c, dict)
                          else getattr(c, "counterexample", None)) or "")
            under = f" under {parent}" if parent else ""
            line = (f"{label} ({statement}{under}) falsified: {reason}"
                    + (f"; mathema claims {key} prints the rows to state"
                       if key and label == "gate" else ""))
            if line not in gate_fails:
                gate_fails.append(line)
        pol = meta.get("mathema.policy")
        if pol and classify_verdict(verdict) == "falsified":
            clause = _policy_clause(name, _claim_statement(c), pol)
            if clause and _volunteered(meta, note) and not POLICY_ROWS_GATE:
                if clause not in r.unaccounted:
                    r.unaccounted.append(clause)
            elif clause:
                r.policy_problems.append(clause)
        if _volunteered(meta, note) and not (pol and POLICY_ROWS_GATE):
            continue
        kind = classify_verdict(verdict)
        if kind in ("proven", "holds") and _group_falsified(meta):
            # one written claim is its rows together: a falsified policy
            # row judging a value the claim names falsifies the claim
            kind = "falsified"
        elif kind in ("proven", "holds") and _group_unknown(meta):
            # and an unknown row leaves the claim unknown
            kind = "unknown"
        own = c.get("accepted") if isinstance(c, dict) else None
        expired = lapsed_risk.get(name) or (
            str(own["expires"]) if (own or {}).get("as") == "risk"
            and not own.get("stale") and lapsed(own, today) else None)
        if expired and kind in ("unknown", "skipped"):
            line = (f"{name} accepted risk expired on {expired}; to accept "
                    f"it again, run: mathema accept {key or 'KEY'} {name} "
                    f"--as risk")
            if (kind == "skipped" and not strict
                    and verdict != "skipped:unknown_but_accepted"):
                r.warnings.append(line)
                r.skipped += 1
                continue
            r.unknown += 1
            r.lapsed.append(line)
            continue
        if verdict == "skipped:unknown_but_accepted":
            # the stored form of an unknown a person accepted as risk
            r.owned += 1
            continue
        if kind == "proven":
            r.proven += 1
            if meta.get("mathema.surface") == "builtin":
                r.builtin_proven += 1
        elif kind == "holds":
            r.holds += 1
        elif kind == "falsified":
            r.falsified += 1
        elif kind in ("unknown", "skipped") and risk_signed(meta, today):
            # a fall a person accepted at the level it fell from
            r.owned += 1
        elif kind == "unknown":
            if name in accepted_risk:
                r.owned += 1
            else:
                r.unknown += 1
                r.unknown_reasons.append((name, _first_sentence(note)))
        elif kind == "skipped" and name in accepted_risk:
            r.owned += 1
        elif kind == "skipped":
            r.skipped += 1
            r.misspecified += verdict == "skipped:misspecified"
            word = ("misspecified" if verdict == "skipped:misspecified"
                    else "unknown")
            r.skipped_reasons.append((name, word, _first_sentence(note)))
    # a falsified claim is a failing check, in every mode; strictness
    # only governs structurally-skipped claims, never wrong or
    # undecided ones
    if r.falsified:
        # a falsified gate names itself and its reason, and the policy
        # rows under it are the same fact; else the policy rows name
        # themselves and the one-word edit; any other falsified claim is
        # counted
        r.problems.extend(gate_fails)
        if r.policy_problems and not gate_fails:
            n = len(r.policy_problems)
            r.problems.append(f"{n} policy row{'s' if n != 1 else ''} to settle: "
                              + "\n".join(r.policy_problems)
                              + (f"\nto list them, run: mathema claims {key}" if key
                                 else ""))
        others = r.falsified - len(r.policy_problems) - len(gate_fails)
        if others > 0:
            r.problems.append(f"{others} falsified claim(s)")
    if r.unknown:
        # an unaccepted unknown is an open epistemic gap: it fails in
        # every mode until it is resolved or a human owns the risk
        # (mathema accept --as risk)
        named = [f"{n} unknown: {why}" if why else f"{n} unknown"
                 for n, why in r.unknown_reasons]
        if named or r.unknown > len(r.lapsed):
            r.problems.append("; ".join(named) if named else
                              f"{r.unknown - len(r.lapsed)} unknown claim(s)")
        r.problems.extend(r.lapsed)
    if strict and r.skipped:
        # a claim mathema could not run is unknown, with its reason,
        # and one misspecified as stated says so; accepted risk is
        # counted in the summary and fails no mode
        named = [f"{n} {word}: {why}" if why else f"{n} {word}"
                 for n, word, why in r.skipped_reasons]
        r.problems.append("; ".join(named) if named else
                          f"{r.skipped} unknown claim(s)")
    if unresolved:
        r.problems.append(f"unresolved names: {', '.join(unresolved)}")
    return r


def _entry_at(path: str, key: str) -> dict:
    """Intent:
        The record entry stored under `key` in the YAML file at `path`,
        or an empty mapping when the file cannot be read.
    """
    import yaml

    from .spec import _SAFE_LOADER
    try:
        with open(path, encoding="utf-8") as fh:
            return (yaml.load(fh, Loader=_SAFE_LOADER)
                    or {}).get(key) or {}
    except OSError:
        return {}


def _first_sentence(note) -> str:
    """A note's first clause, short enough for a summary line: `x = nan
    gives nan, nothing to compare`."""
    text = (note or "").strip()
    head = text.split(". ", 1)[0].split("; ", 1)[0]
    head = head.replace("the only listed point, ", "")
    head = head.replace(", gives", " gives").replace(", raises", " raises")
    head = head.replace(" back, so there is no value to compare with",
                        ", nothing to compare with")
    return head[:120]


def _risk_acceptances(entry: dict | None) -> list:
    """Intent:
        `(name, acceptance)` for each claim of this record a human has
        accepted as risk whose acceptance is not stale.
    """
    return [(c.get("name"), c.get("accepted"))
            for c in (entry or {}).get("claims") or []
            if (c.get("accepted") or {}).get("as") == "risk"
            and not (c.get("accepted") or {}).get("stale")]


def _today() -> str:
    """Intent: the current date, ISO."""
    import datetime
    return datetime.date.today().isoformat()


def _accepted_risk(entry: dict | None,
                   today: "str | None" = None) -> frozenset:
    """Intent:
        The names of this record's claims a human has accepted as risk
        (and whose acceptance is neither stale nor lapsed on `today`,
        the current date when None), the one exemption the gate grants
        to an unknown or skipped verdict.
    """
    from .transitions import lapsed
    today = today or _today()
    return frozenset(name for name, acc in _risk_acceptances(entry)
                     if not lapsed(acc, today))


def _risk_state(entry: dict | None) -> tuple:
    """Intent:
        `(accepted, lapsed)` for this record today: `_accepted_risk`
        and `_lapsed_risk`, what the gate reads for its risk
        acceptances.
    """
    return _accepted_risk(entry), _lapsed_risk(entry)


def _lapsed_risk(entry: dict | None, today: "str | None" = None) -> dict:
    """Intent:
        The claims of this record whose risk acceptance has lapsed on
        `today` (the current date when None), each with the date it
        expired.
    """
    from .transitions import lapsed
    today = today or _today()
    return {name: str(acc["expires"]) for name, acc in _risk_acceptances(entry)
            if lapsed(acc, today)}


def _split_unparseable(claims: list, grammar: str, fn,
                       authored: set) -> tuple:
    """Intent:
        `(readable, unreadable)`: the claims kept for adjudication, and
        `(name, error)` for each claim an authoring surface states
        (its name in `authored`) whose mathema-grammar statement does
        not parse, and for each claim whose stored text mathema cannot
        write (`CanonicalTextError`), so that claim is reported on its
        own while the others are adjudicated. Any other claim only the
        verified record holds is kept as it is.
    """
    from .conjecture import InvalidConjecture
    from .spec import claims_fingerprint
    from .conjecture import CanonicalTextError
    readable, unreadable = [], []
    for c in claims:
        try:
            claims_fingerprint([c], grammar, fn)
        except CanonicalTextError as e:
            unreadable.append((c.get("name") or c.get("statement"), e))
            continue
        except InvalidConjecture as e:
            if c.get("name") in authored:
                unreadable.append((c.get("name") or c.get("statement"), e))
                continue
        readable.append(c)
    return readable, unreadable


def split_unparseable_entry(entry: dict) -> tuple:
    """Intent:
        `(readable_entry, unreadable)`: a declared entry (the shape
        `authoring.retrieve` returns) with each claim whose statement
        does not parse left out, and `(name, error)` for each claim
        left out, so one bad claim is reported on its own while the
        function's other claims are adjudicated. A row
        `spec.entry_claims` passes over (a past verdict, or no
        statement) is kept as it is.
    """
    from .conjecture import InvalidConjecture
    from .spec import _declared_conjecture
    grammar = entry.get("grammar", "mathema")
    readable, unreadable = [], []
    for c in entry.get("claims") or []:
        if (c.get("statement") or c.get("law")) and "verdict" not in c:
            try:
                _declared_conjecture(c, grammar)
            except InvalidConjecture as e:
                unreadable.append((c.get("name") or c.get("statement"), e))
                continue
        readable.append(c)
    if not unreadable:
        return entry, []
    out = dict(entry)
    out["claims"] = readable
    return out, unreadable


def unparseable_claim_message(key: str, name: str, where: "str | None",
                              error, rerun: str = "verify",
                              location: "dict | None" = None) -> str:
    """Intent:
        The one line naming a declared claim that does not parse, with
        the parser's message and where to correct it; for a claim that
        parses but whose stored text does not read back as it
        (`CanonicalTextError`), `canonical_text_defect_message` at
        `location`.
    """
    from .conjecture import CanonicalTextError
    if isinstance(error, CanonicalTextError):
        return canonical_text_defect_message(key, name, where, error, location)
    where = where or "its docstring or claims file"
    return (f"{key}: claim {name!r} declared in {where} does not parse "
            f"({error}); correct it there and re-run {rerun}")


def claim_location(root: str, source: "str | None", key: str,
                   name: str) -> "dict | None":
    """Intent:
        Where claim `name` of `key` is stated in the claims file or
        record at `source` (relative to `root`), as `{"file", "line",
        "text"}` (the line holding its statement, stripped), or None
        when there is no source or the claim is not found in it.
    """
    from .spec import claim_statement_line
    if not source:
        return None
    path = os.path.join(root, source)
    line = claim_statement_line(path, key, name)
    if line is None:
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read().splitlines()[line - 1].strip()
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return {"file": source, "line": line, "text": text}


def canonical_text_defect_message(key: str, name: str, where: "str | None",
                                  error, location: "dict | None" = None,
                                  command: str = "verify") -> str:
    """Intent:
        The diagnostic for a claim whose stored text mathema cannot
        write (`CanonicalTextError`): a summary line naming the function
        and the claim, then `Error: <title>`, where the claim is stated
        (`on <file> line <n>, claim <name> of <key>:` and the quoted
        line, when `location` is known, else the claim, the function and
        the file or docstring, and the claim's text), and one sentence
        saying it is a defect in mathema to report and what became of
        the claim in this `command` run.
    """
    shown = where or "its docstring or claims file"
    # :draft
    done = ("was not checked" if command == "verify"
            else "was not compared with its record")
    # :draft
    summary = (f"{key}: claim {name!r} {done}: mathema cannot write its "
               f"stored text, a defect in mathema's rendering of the claim")
    # :draft
    lines = [summary, "", "Error: mathema cannot write this claim's stored text", ""]
    if location is not None:
        # :draft
        lines.append(f"  on {location['file']} line {location['line']}, "
                     f"claim {name} of {key}:")
        lines.append(f"  {location['line']}:   {location['text']}")
    else:
        # :draft
        lines.append(f"  claim {name} of {key}, in {shown}:")
        stated = getattr(error, "text", None)
        if stated:
            lines.append(f"      {stated}")
    # :draft
    problem = getattr(error, "problem", None) or "it does not read back"
    rendered = getattr(error, "text", None)
    wrote = f" ({rendered})" if rendered else ""
    if command == "verify":
        # :draft
        became = ("the claim is unchecked this run and no record was written "
                  "for it (an earlier record of it is kept as it was, and its "
                  "function is checked again on every run until mathema can "
                  "write the claim's stored text)")
    else:
        # :draft
        became = ("its record is left as it was and verify reports it the "
                  "same way")
    # :draft
    lines += ["", f"The text mathema wrote for it{wrote} does not read back "
                  f"as the claim: {problem}; this is a defect in mathema, not "
                  f"in the claim, so please report it with this claim, and "
                  f"{became}."]
    return "\n".join(lines)


@dataclass
class VerifyResult:
    """One sweep: the per-key report lines, every problem found (empty
    means the run passes), how many keys were fresh vs re-adjudicated,
    and every claim grammar seen in the project.

    `authoring_errors` lists the problems that are the author's to fix
    on an authoring surface (a declared claim that does not parse),
    which the CLI exits 2 on rather than 1.

    `quiet` holds the indices in `lines` of each fresh, passing key's
    rows, the ones `mathema verify` prints only with `--verbose`.

    `keys` is the same sweep as structured data rather than prose;
    one entry per key with `why` it was looked at, its gate counts,
    and its claim rows in `records.claim_row()`'s vocabulary. `lines`
    renders from the same facts, so a machine consumer never parses
    the prose.
    """
    lines: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    fresh: int = 0
    adjudicated: int = 0
    grammars_seen: set = field(default_factory=set)
    nothing_declared: bool = False
    keys: list = field(default_factory=list)
    authoring_errors: list = field(default_factory=list)
    # the indices in `lines` of the rows of keys that were fresh and
    # passed, which the text report leaves out unless asked for them
    quiet: set = field(default_factory=set)


def _declared_reference_triples(refs) -> list:
    """Intent:
        A declared entry's references in either authored shape, the
        flat list of `{title, url, via}` dicts, or the nested-by-role
        dict the record itself writes, as `(title, url, via)`
        triples.
    """
    out: list = []

    def add(r, via):
        if not isinstance(r, dict):
            return
        title = (r.get("title") or r.get("url") or "").strip()
        if title:
            out.append((title, r.get("url"), r.get("via") or via))

    if isinstance(refs, dict):
        for via, items in refs.items():
            for r in items or []:
                add(r, via)
    else:
        for r in refs or []:
            add(r, "reference")
    return out


def _heal_concepts(key, fn, facts_now, merged_entry: dict, verified_info,
                   root: str, write_yaml) -> None:
    """Intent:
        Freshness skips re-adjudication, but declared concepts and
        reference links live outside the claims fingerprint (a
        docstring `Concepts:` edit changes neither the form hash nor
        the claim set), so the record's declared-concept and
        reference sections are recomputed and rewritten in place when
        they moved, the same in-place healing the memoization rung
        already gets.
    """
    from .concepts import flat_union, normalize_concept

    if not verified_info:
        return
    entry = verified_info["entry"]
    declared_now = list(getattr(facts_now, "doc_concepts", []) or [])
    for t in (merged_entry.get("meta") or {}).get("concepts") or []:
        t = normalize_concept(str(t))
        if t and t not in declared_now:
            declared_now.append(t)
    from .spec import group_references
    triples = list(getattr(facts_now, "doc_refs", []) or [])
    for triple in _declared_reference_triples(
            merged_entry.get("references")):
        if triple not in triples:
            triples.append(triple)
    refs_now = group_references(triples)

    meta = dict(entry.get("meta") or {})
    sources = dict(meta.get("mathema.concept_sources") or {})
    changed = False
    if sources.get("declared", []) != declared_now:
        if declared_now:
            sources["declared"] = declared_now
        else:
            sources.pop("declared", None)
        meta["mathema.concept_sources"] = sources
        meta["concepts"] = flat_union(sources)
        entry["meta"] = meta
        entry["concepts"] = flat_union(sources)
        changed = True
    if refs_now and (entry.get("references") or {}) != refs_now:
        entry["references"] = refs_now
        changed = True
    if changed:
        recorded_form = (entry.get("identity") or {}).get("form")
        write_yaml(os.path.join(root, verified_info["source"]), {key: entry},
                   header=f"machine record; binds to form {recorded_form}")


def _namespace_python_forms(entry: dict) -> bool:
    """Intent:
        Rewrite, in place, every form hash `entry` stores for the code
        it describes as `<frontend>:<sha>` (`identity.namespaced_form`):
        `identity.form`, each dependency's `form`, and each hash in
        `meta["mathema.provenance"]["body_hashes"]`. True when one was
        bare and now carries `py:`.

    Notes:
        The forms stamped by a human act (a claim's `accepted.form`,
        the `locked` stamp) are left as written; they are read through
        `identity.same_form` wherever they are compared.
    """
    changed = False
    identity = entry.get("identity")
    if isinstance(identity, dict) and isinstance(identity.get("form"), str):
        form = namespaced_form(identity["form"])
        if form != identity["form"]:
            identity["form"] = form
            changed = True
    for dep in entry.get("dependencies") or []:
        if isinstance(dep, dict) and isinstance(dep.get("form"), str):
            form = namespaced_form(dep["form"])
            if form != dep["form"]:
                dep["form"] = form
                changed = True
    provenance = (entry.get("meta") or {}).get("mathema.provenance")
    hashes = provenance.get("body_hashes") if isinstance(provenance, dict) else None
    if isinstance(hashes, dict):
        for name, value in list(hashes.items()):
            if isinstance(value, str) and namespaced_form(value) != value:
                hashes[name] = namespaced_form(value)
                changed = True
    return changed


def _apply_declared_extras(rec, merged_entry: dict) -> None:
    """Intent:
        Entry-level declared extras from the claims file join the
        record: `meta.concepts` unions into the declared provenance
        (concepts are tags), and `references` append with their stated
        `via` (references are links, evidence, analysis, policy).
        Both authoring surfaces, docstring and declared spec,
        land identically.
    """
    from .concepts import Concept, flat_union, normalize_concept

    entry_meta = merged_entry.get("meta") or {}
    tokens = [normalize_concept(str(t))
              for t in entry_meta.get("concepts") or []]
    tokens = [t for t in tokens if t]
    if tokens:
        sources = dict((rec.meta or {}).get("mathema.concept_sources") or {})
        declared = list(sources.get("declared") or [])
        for t in tokens:
            if t not in declared:
                declared.append(t)
                rec.concepts.append(Concept(t, "declared"))
        sources["declared"] = declared
        rec.meta = {**(rec.meta or {}),
                    "concepts": flat_union(sources),
                    "mathema.concept_sources": {k: v for k, v in
                                                sources.items() if v}}
    for title, url, via in _declared_reference_triples(
            merged_entry.get("references")):
        triple = (title, url, via)
        if triple not in rec.facts.doc_refs:
            rec.facts.doc_refs.append(triple)




def _drop_retired_declared(key: str, current_claims: list,
                           verified_entry: dict,
                           source: "str | None") -> "tuple[list, list]":
    """Intent:
        A claim accepted as a discovery is a genuine exit, but an
        authoring surface can lag behind the decision (a docstring
        cannot be rewritten by an acceptance at all): the same law
        would re-adjudicate and regenerate the falsification a human
        already dispositioned, silently, on the next real sweep. Any
        declared claim whose name AND canonical law match a retired
        discovery row is dropped here with a non-fatal note naming the
        remedy; a different law under the same name is new authorship
        and adjudicates normally.
    """
    from .acceptance import _same_law_as, honoured_retirements
    discoveries = honoured_retirements(verified_entry, "discoveries")
    if not discoveries or not current_claims:
        return current_claims, []
    matchers = []
    for row in discoveries:
        if not row.get("name"):
            continue
        stmt = row.get("statement") or row.get("law") or ""
        # a statement-less retired row (an older record's shape) cannot
        # be law-compared and retires its name outright
        matchers.append((row["name"], _same_law_as(stmt, key) if stmt else None))
    if not matchers:
        return current_claims, []
    kept: list = []
    notes: list = []
    where = f"in {source}" if source else "on its authoring surface"
    for c in current_claims:
        stmt = c.get("statement") or c.get("law") or ""
        name = c.get("name")
        if any(n == name and (same is None or same(stmt))
               for n, same in matchers):
            notes.append(
                f"note {key}: claim {name!r} is still declared {where} "
                "but retired as a discovery; remove it or restate it "
                "(not checked)")
        else:
            kept.append(c)
    return kept, notes


def _indented(text: str) -> str:
    """`text` with each line indented two spaces, under the note it
    belongs to."""
    return "\n".join(f"  {line}" for line in text.splitlines())


def _initially_falsified_hint(key: str, probes: list,
                         verified_entry: dict,
                         library_source: "str | None" = None) -> list:
    """Intent:
        The one-time teaching line for a claim that falsified on its
        FIRST adjudication: a failed authoring experiment, which the
        store keeps until a human signs it off, since membership never
        silently shrinks. Names the exits and the cheap path that
        writes nothing. A claim the record already knew is
        re-falsifying, which is a regression, not an experiment, and
        gets no line. A library key's row (`library_source` names the
        claims file stating it) is wrong about the installed library:
        its line names the row, recording it as a discovery, and
        correcting it in that file.
    """
    from ._missing_words import options
    from .records import classify_verdict
    known = {c.get("name") for c in (verified_entry.get("claims") or [])
             if c.get("name")}
    known |= {d.get("name") for d in (verified_entry.get("discoveries") or [])
              if d.get("name")}
    fresh = [p for p in probes
             if classify_verdict(getattr(p, "verdict", "")) == "falsified"
             and getattr(p, "name", None) not in known
             and (getattr(p, "meta", None) or {}).get("mathema.surface") != "mathema"]
    if not fresh:
        return []
    lines = []
    for p in list(fresh):
        gate_meta = (getattr(p, "meta", None) or {}).get("mathema.gate") or {}
        if gate_meta.get("reason"):
            lines.append(f"note {key}: gate ({p.statement}) initially "
                         f"falsified: {gate_meta['reason']}. The claim is kept "
                         f"until one of these is done:\n"
                         + _indented(options([f"to see the rows to state, run: "
                                              f"mathema claims {key}", "change f"])))
            fresh.remove(p)
            continue
        pol = (getattr(p, "meta", None) or {}).get("mathema.policy") or {}
        clause = _policy_clause(p.name, p.statement, pol) if pol else None
        if clause:
            lines.append(f"note {key}: {p.name} initially falsified; "
                         + clause[len(str(p.name)):].lstrip(":,").strip().replace(
                             "; change the word or the code",
                             ". Change the word in the claims file, or change f."))
            fresh.remove(p)
            continue
        meta = getattr(p, "meta", None) or {}
        found = meta.get("mathema.conditioning")
        from .gates import computation_line_of
        parent = computation_line_of(meta)
        if found or parent:
            # a computation line, or a claim that is its own, that
            # missed the mathematics: what the conditioning at the
            # witness says, and the ways out
            from ._conditioning import fixes as conditioning_fixes
            owner = next((q for q in probes
                          if parent is not None and q.name == parent), None)
            from .conjecture import INFINITY_OFFER
            fixes = conditioning_fixes(
                found, str(p.name), key, parent,
                whole=owner is not None and classify_verdict(
                    owner.verdict) in ("proven", "derived"),
                offer=(meta.get(INFINITY_OFFER) or {}).get("words"))
            words = (found or {}).get("words") or (
                "no conditioning was read at its witness, so whether the "
                "loss is inherent is not decided")
            lines.append(f"note {key}: {p.name} initially falsified: "
                         f"{words}:\n" + _indented(options(fixes)))
            fresh.remove(p)
    if not fresh:
        return lines
    names = ", ".join(sorted(str(p.name) for p in fresh))
    if library_source is not None:
        accepts = [f"to record the falsification as a discovery, run: mathema "
                   f"accept {key} {p.name} --as discovery"
                   for p in sorted(fresh, key=lambda p: str(p.name))]
        return lines + [
            f"note {key}: {names} initially falsified: the "
            f"installed library does not do what the row states:\n"
            + _indented(options(accepts + [
                f"correct the row in {library_source}, then run: mathema "
                f"accept {key} {p.name} --as superseded"
                for p in sorted(fresh, key=lambda p: str(p.name))]))]
    return lines + [f"note {key}: {names} initially falsified. A "
            f"declared claim is kept until a human decides it:\n"
            + _indented(options([
                "fix the code",
                f"to record it as a discovery, run: mathema accept {key} <claim> "
                f"--as discovery",
                f"to replace it with a corrected claim, edit it, then run: "
                f"mathema accept {key} <claim> --as superseded",
                f"to try a spelling first (it writes nothing), run: mathema "
                f"check {key} --claim \"...\""]))]


def _strip_retired_probes(key: str, probes: list, verified_entry: dict,
                          already_noted: set) -> "tuple[list, list]":
    """Intent:
        The function-attached surfaces (docstring, decorator) reach
        adjudication inside `check()` itself, past the declared-set
        filter, so a retired law re-entering from there is stripped
        again on the way out, before gating and the record write. The
        note is emitted once per name per key.
    """
    from .acceptance import _same_law_as, honoured_retirements
    discoveries = honoured_retirements(verified_entry, "discoveries")
    if not discoveries or not probes:
        return probes, []
    matchers = []
    for row in discoveries:
        if not row.get("name"):
            continue
        stmt = row.get("statement") or row.get("law") or ""
        matchers.append((row["name"], _same_law_as(stmt) if stmt else None))
    if not matchers:
        return probes, []
    kept: list = []
    notes: list = []
    for p in probes:
        name = getattr(p, "name", None)
        stmt = getattr(p, "statement", "") or ""
        if any(n == name and (same is None or same(stmt))
               for n, same in matchers):
            if (getattr(p, "meta", None) or {}).get("mathema.companion_of") \
                    or (getattr(p, "meta", None) or {}).get("mathema.surface") == "mathema":
                # a retired float companion is respawned by every proof of
                # its parent, and a retired policy row by every check;
                # retirement is the standing disposition
                continue
            if name not in already_noted:
                notes.append(
                    f"note {key}: claim {name!r} is still declared on its "
                    "authoring surface but retired as a discovery; remove "
                    "it or restate it (not checked)")
                already_noted.add(name)
        else:
            kept.append(p)
    return kept, notes


def _auto_claim_name(row: dict) -> "str | None":
    """Intent:
        The name an unnamed declared claim row resolves to when parsed,
        or None when the row does not parse.
    """
    from .conjecture import InvalidConjecture
    from .spec import entry_claims
    try:
        (cj,) = entry_claims({"claims": [row]})
    except (InvalidConjecture, ValueError):
        return None
    return cj.name


def _union_verified_membership(current_claims: list,
                               verified_entry: dict) -> list:
    """Intent:
        The declared claim set, widened with every verified claim not
        present by name, reconstructed from its recorded statement and
        fields so it keeps being adjudicated. A law retired as a
        discovery and a name accepted as historical never resurrect; a
        live row under a superseded name is the superseding version,
        and a live row stating a different law under a discovered name
        is new authorship, so both are membership like any other.
        Suggestion rows (surface mathema) and rows with no statement
        are not membership.

    Notes:
        A declared claim with no written name is present under the name
        its statement auto-names to, the name its verified row carries;
        the row's statement is the canonical spelling, which need not
        match the text the author wrote.
    """
    if not verified_entry:
        return current_claims
    have = {c.get("name") or _auto_claim_name(c) for c in current_claims}
    out = list(current_claims)
    from .acceptance import _same_law_as, honoured_retirements
    historical = {r.get("name") for r in
                  honoured_retirements(verified_entry, "historical")}
    discovered = []
    for r in honoured_retirements(verified_entry, "discoveries"):
        law = r.get("statement") or r.get("law") or ""
        discovered.append((r.get("name"), _same_law_as(law) if law else None))
    for row in verified_entry.get("claims") or []:
        name = row.get("name")
        statement = row.get("statement") or row.get("law")
        if not name or not statement or name in have or name in historical:
            continue
        if any(n == name and (same is None or same(statement))
               for n, same in discovered):
            continue
        meta = row.get("meta") or {}
        if meta.get("mathema.surface") in ("mathema", "builtin",
                                                "types"):
            continue
        if name == "dependencies_current":
            # the per-record dependency freshness probe is synthesized
            # each sweep, never a declared claim
            continue
        if meta.get("mathema.companion_of"):
            # a float companion is spawned by its parent's proof on every
            # adjudication, never a declared claim of its own
            continue
        # the row's statement is the canonical text, self-contained,
        # and the structured fields ride beside it; reconstruction
        # reads them directly, never a rendered condition (`condition`
        # is the region the EVIDENCE covered, which on the derive
        # route may be narrower than the claim's own domain)
        from .spec import authored_route
        rebuilt = {"name": name, "statement": statement,
                   "route": authored_route(row)}
        for field_name in ("domain", "grammar", "tolerance"):
            if row.get(field_name) is not None:
                rebuilt[field_name] = row[field_name]
        rebuilt.setdefault("meta", {})["mathema.membership"] = \
            "repopulated-from-verified"
        out.append(rebuilt)
    return out


def claims_now(key: str, fn, file_entry: dict, verified_entry: dict,
               conflicts: list, source: "str | None") -> dict:
    """Intent:
        The claim set a sweep adjudicates for one function, from its
        authoring surfaces (`file_entry` merged over the live
        function's own claims) and its verified record, with the
        fingerprint the record's freshness is compared on. Returns a
        dict: `entry` (the merged entry carrying those claims),
        `claims`, `grammar`, `fingerprint`, `retired_notes` (one note
        per declared claim already retired as a discovery) and
        `unreadable` (`(name, error)` per authored claim that does not
        parse).

    Raises:
        InvalidConjecture: a claim the fingerprint cannot read.

    Notes:
        A claim named in an authoring `conflicts` entry is left out; one
        named in a `canonical-text-defect` entry is left out and listed
        in `unreadable` with its error.
        A pending supersession keeps the verified version. The verified
        layer is append-only in membership: a claim removed from every
        authoring surface is rebuilt from its verified row, so the set
        never silently shrinks; its exits are a discovery and a
        historical acceptance, never deletion.
    """
    from .authoring import resolve_declared
    from .conjecture import GRAMMAR
    from .spec import stored_claims_fingerprint
    from .sync import apply_verified_wins
    withheld = {c["claim"] for c in conflicts
                if c.get("kind") == "authoring"}
    merged = resolve_declared(fn, file_entry=file_entry)
    claims = [c for c in merged.get("claims") or []
              if c.get("name") not in withheld]
    if verified_entry:
        claims = apply_verified_wins(claims, conflicts, verified_entry)
    claims = _union_verified_membership(claims, verified_entry)
    claims, retired_notes = _drop_retired_declared(key, claims,
                                                   verified_entry, source)
    grammar = merged.get("grammar", GRAMMAR)
    authored = {c.get("name") for c in merged.get("claims") or []}
    claims, unreadable = _split_unparseable(claims, grammar, fn, authored)
    defects = {c["claim"]: c["error"] for c in conflicts
               if c.get("kind") == "canonical-text-defect"}
    if defects:
        claims = [c for c in claims if c.get("name") not in defects]
        named = {name for name, _ in unreadable}
        unreadable += [(name, e) for name, e in defects.items() if name not in named]
    entry = dict(merged)
    entry["claims"] = claims
    return {"entry": entry, "claims": claims, "grammar": grammar,
            "fingerprint": stored_claims_fingerprint(claims, grammar, fn),
            "retired_notes": retired_notes, "unreadable": unreadable}


def verify_project(root: str = ".", *, all: bool = False,
                   strict: bool = True,
                   trials_downscale: float | None = None,
                   only: "list | None" = None,
                   files: "list | None" = None,
                   trials_scale: float | None = None) -> VerifyResult:
    """The test-runner sweep as a library call: for every key the
    declared/verified stores know, re-adjudicate if the function's form
    hash, claims fingerprint, or a dependency changed (`all=True`
    forces everything), rewrite the record, and gate each key's
    adjudicated claims through `gate`. `only` restricts the sweep to the
    given dotted keys (the single-key re-verify the reconcile workflow
    points at); None sweeps the whole population. `files` names claims
    files whose every entry is adjudicated up front, whether or not the
    project calls it (`claims_file_entries`); with `files` the sweep is
    restricted to their entries plus any `only` keys.

    Notes:
        `dependencies_current` claims are settled AFTER the whole sweep
        has written its records, so a caller adjudicated before its
        callee in the same run still reads the callee's fresh record;
        the sweep's outcome does not depend on key order.

    Raises:
        ImportError: a registered claim family's package fails to load
            (`families._require_every_family`), before any key is swept.
    """
    from . import families
    families._require_every_family()
    from .probing import resolve_trials_downscale
    trials_scale = resolve_trials_downscale(trials_downscale, trials_scale)
    import warnings

    from .analysis import StateDependenceWarning
    with warnings.catch_warnings():
        # analyze()'s state-outside warning is real, useful signal on a
        # single function, but a sweep would print it per stateful key
        # (twice: the freshness analyze and the battery's own) and
        # drown the report, whose rows and gate lines already carry the
        # same fact. Same reasoning, same fix, as audit's and
        # inventory's own analyze shields; only this category is
        # silenced, every other warning still surfaces.
        warnings.simplefilter("ignore", StateDependenceWarning)
        from ._run_scope import run_scope
        with run_scope():
            return _verify_sweep(root, all=all, strict=strict,
                                 trials_scale=trials_scale, only=only,
                                 files=files)


def resolve_claims_file(target: str, root: str = ".") -> "str | None":
    """Intent:
        The claims file a `mathema verify` target names, or None when
        the target is not a path to one (a dotted key). A path is read
        as given, then under `root`; `mathema/compendium/...`, the
        spelling a record gives a bundled file, names the file mathema
        ships.
    """
    import os
    if not target.endswith((".yaml", ".yml")):
        return None
    from .compendium import _bundled_dir
    candidates = [target, os.path.join(root, target)]
    prefix = os.path.join("mathema", "compendium") + os.sep
    if target.replace("/", os.sep).startswith(prefix):
        candidates.append(os.path.join(
            _bundled_dir(), target.replace("/", os.sep)[len(prefix):]))
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _defines_only(entry) -> bool:
    """Whether a claims-file entry only states its runtime's definitions
    (`defines:`) and no claim: a key with nothing to adjudicate."""
    return (isinstance(entry, dict) and bool(entry.get("defines"))
            and not entry.get("claims"))


def claims_file_entries(path: str, root: str,
                        library_claims: dict) -> "tuple[dict, bool, list]":
    """Intent:
        The entries of one claims file as the sweep adjudicates them:
        `(entries, is_library, lines)`, `entries` mapping each key to
        `{"entry", "source"}`, `is_library` whether the file declares
        `compendium:`, and `lines` the one-line notes the sweep prints.
        A compendium file's key takes the entry that applies to it
        (`load_library_claims`, where a project file's rows merge with
        the bundled ones by name), else the file's own, stamped as
        compendium testimony.

    Notes:
        A compendium file whose library is not importable, or is
        installed outside the file's `versions` range, contributes no
        entries and one line saying which; so does one naming the
        project's own package.
    """
    from .compendium import (_display_path, _installed_version,
                             applicable_tag, mark_row_versions,
                             names_own_package, pop_library_fields)
    from .spec import read_claims_file, stamp_library_rows
    where = _display_path(path, root)
    data = read_claims_file(path, where) or {}
    file_grammar = data.pop("grammar", None)
    library, versions, aliases = pop_library_fields(data)
    entries: dict = {}
    if library is None:
        for key, entry in data.items():
            if isinstance(entry, dict) and not _defines_only(entry):
                entry = dict(entry)
                if file_grammar:
                    entry.setdefault("grammar", file_grammar)
                entries[key] = {"entry": entry, "source": where}
        return entries, False, []
    if names_own_package(library, root) and not where.startswith(
            os.path.join("mathema", "compendium")):
        return {}, True, [
            f"note {where}: `compendium: {library}` names this project's "
            f"own package; nothing in it was checked"]
    tag = applicable_tag(library, versions, aliases)
    lines: list = []
    if tag is None:
        installed = _installed_version(library, aliases)
        if installed is None:
            return {}, True, [f"note {where}: {library} is not importable "
                              f"here; nothing in it was checked"]
        # installed outside the file's range: every row is adjudicated
        # against the installed version and marked outside its range,
        # so it is recorded and never used as a fact
        tag = f"compendium:{library}-{'.'.join(installed.split('.')[:2])}"
        for entry in data.values():
            for row in (entry.get("claims") or []
                        if isinstance(entry, dict) else []):
                if isinstance(row, dict):
                    row.setdefault("versions", versions)
        lines.append(
            f"note {where}: {library} {installed} is outside the file's "
            f"range {versions}; its rows are checked against "
            f"{library} {installed} and never used as facts here (`mathema "
            f"compendium export {library}` writes the rows that hold into "
            f"a project compendium for this version)")
    stamp_library_rows(data, tag)
    mark_row_versions(data, library, aliases)
    if lines:
        # the file's functions are library functions here too, so each
        # row reads as it does in range (defaults held, the corner rule
        # on definition rows, no empty-input line); only no row of the
        # file is registered as a fact
        from .compendium import know_keys
        know_keys(key for key, entry in data.items()
                  if isinstance(entry, dict) and not _defines_only(entry))
    for key, entry in data.items():
        if not isinstance(entry, dict) or _defines_only(entry):
            continue
        info = library_claims.get(key)
        if info and lines:
            # the key's applicable rows stay; this file's rows join them
            names = {r.get("name") for r in info["entry"].get("claims") or []}
            merged = dict(info["entry"])
            merged["claims"] = list(info["entry"].get("claims") or []) + [
                r for r in entry.get("claims") or []
                if r.get("name") not in names]
            entries[key] = {"entry": merged, "source": info["source"]}
            continue
        entries[key] = ({"entry": info["entry"], "source": info["source"]}
                        if info else {"entry": entry, "source": where})
    return entries, True, lines


def _defaults_moved(fn, merged_entry: dict, verified_entry: dict) -> bool:
    """Intent:
        Whether a library function's calls would now pass a different
        value than the record states (`mathema.defaults` on each row,
        per function the claim calls): a default the installed library
        changed, a parameter added or removed. Such a record is stale even though the claims and the
        form are not.
    """
    from .conjecture import claim_defaults
    from .spec import entry_claims
    try:
        current = entry_claims(merged_entry or {})
    except Exception:
        return False
    now: dict = {}
    for cj in current:
        resolved = claim_defaults(fn, cj)
        if resolved:
            now[cj.name] = resolved
    names = {cj.name for cj in current}
    recorded = {c.get("name"): (c.get("meta") or {}).get("mathema.defaults")
                for c in (verified_entry or {}).get("claims") or []
                if c.get("name") in names
                and (c.get("meta") or {}).get("mathema.defaults")}
    return now != recorded


def _language_definition_moved(fn, merged_entry: dict,
                               verified_entry: dict) -> "str | None":
    """Intent:
        Why a record no longer stands on the languages it read, as the
        sentence verify reports, or None when it does. A row whose
        verdict rested on running a language's own membership
        (`mathema.rests_on_membership`) is never fresh, since no stamp
        covers what that membership depends on. Otherwise a language
        whose regular-language definition differs from the one stamped
        on a row (`mathema.language_definitions`) has moved; so has one
        that was stamped and now states no definition or does not
        resolve, and the language of a validator's membership statement
        once the pattern the function reads is another one. A row whose
        verdict rests on a definition checked against the language's
        membership also stamps that membership's code
        (`mathema.language_memberships`); the language has moved when
        that code is another one or no longer resolves. A language
        the record never stamped has not moved: the record made no
        statement about it.
    """
    from .conjecture import language_definition_stamp, _language_membership_stamp
    from .spec import entry_claims
    recorded: dict = {}
    memberships: dict = {}
    for c in (verified_entry or {}).get("claims") or []:
        meta = c.get("meta") or {}
        ran = meta.get("mathema.rests_on_membership")
        if ran:
            return (f"the verdict rests on running the membership of {ran[0]}, which "
                    f"the record does not stamp")
        stamp = meta.get("mathema.language_definitions")
        if stamp:
            recorded.setdefault(meta.get("mathema.companion_of") or c.get("name") or "",
                                {}).update(stamp)
        ran = meta.get("mathema.language_memberships")
        if ran:
            memberships.setdefault(meta.get("mathema.companion_of") or c.get("name") or "",
                                   {}).update(ran)
    if not recorded and not memberships:
        return None
    try:
        current = entry_claims(merged_entry or {})
    except Exception:
        return None
    for cj in current:
        was = recorded.get(cj.name)
        if not was:
            continue
        now = language_definition_stamp(cj, fn)
        for language, digest in sorted(was.items()):
            if now.get(language) != digest:
                return f"the definition of {language} moved"
    for cj in current:
        was = memberships.get(cj.name)
        if not was:
            continue
        now = _language_membership_stamp(cj, fn, set(was))
        for language, identity in sorted(was.items()):
            if now.get(language) != identity:
                return f"the definition of {language} moved"
    return None


def _fired_triggers(*, form, claims, defaults, pseudo_infinity, definitions,
                    provenance, library_version, premises, dependency,
                    language_definition=None) -> list[str]:
    """The triggers that make a function invalidated, changed since its
    record, in `transitions.OWN_TRIGGERS` order with `dependency` last:
    each one that fired."""
    fired = {"form": form, "provenance": provenance, "defaults": defaults,
             "claims": claims, "pseudo-infinity": pseudo_infinity,
             "library-version": library_version is not None and library_version is not False,
             "definition-rows": definitions, "premises": premises,
             "language-definition": language_definition is not None,
             "dependency": dependency}
    return [name for name, on in fired.items() if on]


def _restamp_freshness(entry: dict, root: str) -> bool:
    """Re-stamp each function dependency's `freshness` in a record
    `entry` against the store as it now stands, so the stamps agree
    with the settled `dependencies_current`. Whether any stamp moved."""
    from .spec import _dependency_state, _verified_view
    verified = _verified_view(root)
    moved = False
    for dep in entry.get("dependencies") or []:
        state = _dependency_state(dep, verified, root)
        if state is not None and dep.get("freshness") != state:
            dep["freshness"] = state
            moved = True
    return moved


def _library_version_moved(merged_entry: dict,
                           verified_entry: dict) -> "tuple | None":
    """Intent:
        `(recorded, installed)` when a library key's record was
        adjudicated against another release of the library than the one
        installed now: a row applying here carries a `mathema.compendium`
        tag (`compendium:pandas-3.0`) other than the one its namesake in
        the record carries (`compendium:pandas-2.2`). Each is shown
        without its `compendium:` prefix. None when every such pair
        agrees.
    """
    def tags(rows) -> dict:
        return {c.get("name"): str((c.get("meta") or {})
                                   .get("mathema.compendium"))
                for c in rows or [] if isinstance(c, dict) and c.get("name")
                and (c.get("meta") or {}).get("mathema.compendium")}
    now = tags((merged_entry or {}).get("claims"))
    was = tags((verified_entry or {}).get("claims"))
    for name in sorted(now):
        if name in was and was[name] != now[name]:
            return (was[name].split(":", 1)[-1], now[name].split(":", 1)[-1])
    return None


def _provenance_moved(facts, verified_entry: dict) -> "str | None":
    """Intent:
        What moved in the provenance of the body `facts` are read by
        since the record was written (`meta["mathema.provenance"]`), as
        `koine.facts.provenance_change` says it: `"body"`, `"frontend"`
        or None. A proof from a body rests on both, so either change
        makes the record stale, and every claim it proved by derive
        with it.
    """
    from .koine.facts import provenance, provenance_change
    return provenance_change(
        provenance(facts),
        (verified_entry.get("meta") or {}).get("mathema.provenance"))


def _pseudo_infinity_moved(fn, facts, merged_entry: dict,
                           verified_entry: dict) -> bool:
    """Intent:
        Whether the operational infinity a claim's computation runs to
        would now differ from what the record states
        (`mathema.pseudo_infinity` on the claim's rows): a changed or
        removed `MATHEMA_PSEUDO_INFINITY`, entry field or `let |inf|
        be`, compared only where it bounds an unbounded direction (P8).
        Such a record is stale, its claims unchanged (P7).
    """
    from dataclasses import replace

    from .conjecture import pseudo_infinity_stamp
    from .records import resolve_pseudo_infinity
    from .spec import entry_claims
    from .types import domain_from_signature
    try:
        current = entry_claims(merged_entry or {})
        parent = domain_from_signature(fn)
    except Exception:
        return False
    function_level = (merged_entry or {}).get("pseudo_infinity")
    now: dict = {}
    for cj in current:
        resolved = replace(cj, resolved_pseudo_infinity=resolve_pseudo_infinity(
            cj.pseudo_infinity, function_level))
        stamp = pseudo_infinity_stamp(resolved, facts, parent)
        if stamp is not None:
            now[cj.name] = stamp
    names = {cj.name for cj in current}
    recorded: dict = {}
    for c in (verified_entry or {}).get("claims") or []:
        meta = c.get("meta") or {}
        # a companion row belongs to the claim it was spawned from
        base = meta.get("mathema.companion_of") or c.get("name") or ""
        stamp = meta.get("mathema.pseudo_infinity")
        if base in names and stamp:
            recorded[base] = stamp
    return now != recorded


def _unsettled_library_hints(key: str, claims: list) -> list:
    """Intent:
        For each library row this sweep left unsettled (declared,
        unknown or skipped), the line naming both ways to settle it:
        accept it as trusted, or let verify adjudicate it against the
        installed library.
    """
    from .compendium import _compendium_hint
    out: list = []
    for c in claims:
        name, verdict, meta, _note = _claim_fields(c)
        if meta.get("mathema.surface") != "compendium":
            continue
        if classify_verdict(verdict) not in ("declared", "unknown",
                                             "skipped"):
            continue
        out.append(_compendium_hint(
            meta.get("mathema.compendium") or "a compendium", name, key,
            verdict))
    return out


def _import_failure(key: str, root: str) -> "str | None":
    """Intent:
        Why the module a dotted key lives in does not import, as
        `importing <module> raises <Error>: <message>`, trying the
        longest module prefix of the key first; None when a prefix
        imports or none could be tried.
    """
    import importlib
    import sys
    if root not in sys.path:
        sys.path.insert(0, root)
    parts = key.split(".")
    for end in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:end])
        try:
            importlib.import_module(module)
            return None
        except ModuleNotFoundError as e:
            if e.name and (module == e.name
                           or module.startswith(e.name + ".")):
                continue
            return f"importing {module} raises ModuleNotFoundError: {e}"
        except Exception as e:
            return f"importing {module} raises {type(e).__name__}: {e}"
    return None


def _docstring_claims_fail(fn) -> bool:
    """Intent:
        Whether a claim in `fn`'s docstring `Claims:` block does not
        parse.
    """
    import inspect

    from .authoring import parse_docstring_claims
    from .conjecture import InvalidConjecture
    from .types import matrix_param_names
    try:
        parse_docstring_claims(inspect.getdoc(fn) or "", matrix_param_names(fn))
    except InvalidConjecture:
        return True
    return False


def _unparseable_claim_name(entry: dict) -> "str | None":
    """The name of the first claim of a declared entry that does not
    parse as a claim, or None when each one does (or has no name)."""
    from .conjecture import claim
    for row in entry.get("claims") or []:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        text = row.get("statement") or row.get("law")
        if not text:
            continue
        try:
            claim(str(text), name=row["name"])
        except Exception:
            return str(row["name"])
    return None


def _no_applicable_file_note(key: str, entry: dict, root: str) -> str:
    """Intent:
        The line for a recorded library key no applicable claims file
        states rows for: the library and installed version, each claims
        file about the library with its range, and that the record is
        kept as it is.
    """
    from .compendium import _installed_version
    from .compendium.status import _library_files
    from .spec import read_claims_file
    library = key.split(".")[0]
    files = _library_files(root).get(library, [])
    aliases: list = []
    for f in files:
        aliases += list(f.get("aliases") or ())
    installed = _installed_version(library, aliases)
    have = (f"{library} {installed}" if installed
            else f"{library}, which is not installed here")

    def states_key(f: dict) -> bool:
        path = f["source"]
        if f.get("path"):
            # a package's file, named by its own absolute path
            path = f["path"]
        elif path.startswith(os.path.join("mathema", "compendium") + os.sep):
            from .compendium import _bundled_dir
            path = os.path.join(_bundled_dir(),
                                os.path.relpath(path, os.path.join(
                                    "mathema", "compendium")))
        else:
            path = os.path.join(root, path)
        try:
            return key in (read_claims_file(path, f["source"]) or {})
        except Exception:
            return False
    ranges = "; ".join(f"{f['source']} states it for {f['versions']}"
                       for f in files if states_key(f))
    return (f"note {key}: no claims file about {key} applies to {have}"
            + (f" ({ranges})" if ranges else "")
            + "; its record is kept as it is and not checked again")


def _out_of_range_notes(root: str, heads: set) -> list:
    """Intent:
        One line for each library in `heads` (the top-level modules the
        swept functions call) that is installed outside the range of
        every claims file about it: its version, each file with its
        range, and the command that shows more.
    """
    from .compendium import _installed_version
    from .compendium.status import _library_files
    files = _library_files(root)
    out: list = []
    for library in sorted(heads):
        about = files.get(library) or []
        if not about or any(f["in_range"] for f in about):
            continue
        aliases: list = []
        for f in about:
            aliases += list(f.get("aliases") or ())
        installed = _installed_version(library, aliases)
        if installed in (None, "*"):
            continue
        groups: dict = {}
        for f in about:
            groups.setdefault((f["origin"], f["versions"]), []).append(
                f["source"])
        ranges = "; ".join(
            f"{paths[0]} ({versions})" if len(paths) == 1 else
            f"{len(paths)} {origin} files under "
            f"{os.path.dirname(os.path.commonprefix(paths)) or '.'}"
            f" ({versions})"
            for (origin, versions), paths in groups.items())
        out.append(f"note {library} {installed} is outside the range of "
                   f"every claims file about it, so none of their rows is "
                   f"used here: {ranges}. `mathema compendium status "
                   f"{library}` shows the calls; verifying a file by path "
                   f"checks its rows against {library} {installed}")
    return out


def _library_population(root: str, verified: dict, declared: dict,
                        library_claims: dict,
                        heads: "set | None" = None) -> dict:
    """Intent:
        The library claim keys this sweep adjudicates, mapped to the
        claims file each one's rows come from: every key a swept
        function calls (through its import aliases, `np.sqrt` is
        `numpy.sqrt`), every key a swept claim names as a premise
        (`assuming numpy.clip.clip_lower holds`, or the bare row name),
        and every key already in the verified store. A project that
        never calls a library adjudicates none of its keys.
    """
    from . import analyze
    from .compendium import _referenced_names, library_keys_called
    from .conjecture import _resolve_func_ref

    if not library_claims:
        return {}
    by_row: dict = {}
    for lkey, info in library_claims.items():
        for c in info["entry"].get("claims") or []:
            if c.get("name"):
                by_row.setdefault(c["name"], set()).add(lkey)
    wanted: set = {k for k in verified if k in library_claims}
    for key in set(verified) | set(declared):
        if key in library_claims:
            continue
        rows = list(((declared.get(key) or {}).get("entry") or {})
                    .get("claims") or [])
        rows += list(((verified.get(key) or {}).get("entry") or {})
                     .get("claims") or [])
        fn = _resolve_func_ref(key, root=root)
        if fn is not None:
            try:
                facts = analyze(fn)
                wanted |= library_keys_called(fn, facts,
                                              library_claims=library_claims)
                from .definitions import called_keys
                reached = called_keys(fn, facts)
                wanted |= reached & set(library_claims)
                if heads is not None:
                    heads.update(k.split(".")[0] for k in reached)
                from .authoring import resolve_declared
                rows += list(resolve_declared(fn, file_entry={})
                             .get("claims") or [])
            except Exception:
                pass
        for name in _referenced_names(rows):
            head, _, row = name.rpartition(".")
            if head in library_claims:
                wanted.add(head)
            wanted |= by_row.get(name, set())
    return {k: library_claims[k]["source"] for k in sorted(wanted)}


def _premise_rows(key: str, root: str, declared: dict,
                  verified: dict) -> list:
    """Intent:
        `[(claim name, [premise reference, ...]), ...]` for the claims
        `key` states in its claims file, its verified record and its
        live function's decorator or docstring: each verdict premise
        (`assuming X holds`, `assuming X is proven`) its claims name.
    """
    from .compendium import _referenced_names
    from .conjecture import _resolve_func_ref

    rows = list(((declared.get(key) or {}).get("entry") or {})
                .get("claims") or [])
    rows += list(((verified.get(key) or {}).get("entry") or {})
                 .get("claims") or [])
    try:
        fn = _resolve_func_ref(key, root=root)
        if fn is not None:
            from .authoring import resolve_declared
            rows += list(resolve_declared(fn, file_entry={})
                         .get("claims") or [])
    except TimeoutError:
        raise
    except Exception:
        pass
    out: list = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        refs = sorted(_referenced_names([row]))
        if refs:
            out.append((row["name"], refs))
    return out


def _reach_of(node: tuple, edges: dict) -> set:
    """Intent:
        Every claim node that `node`'s premises lead to through
        `edges`, directly or through other claims' premises.
    """
    reach: set = set()
    stack = list(edges.get(node, {}).values())
    while stack:
        here = stack.pop()
        if here in reach:
            continue
        reach.add(here)
        stack.extend(edges.get(here, {}).values())
    return reach


def call_order(keys: list, edges: dict) -> list:  # :draft
    """Intent:
        `keys` with each key after the keys it calls (`edges` maps a key
        to the keys it calls; a callee outside `keys`, and a key calling
        itself, order nothing). Keys that call each other, a strongly
        connected component, come together, each once, in the order
        they were given; any other key keeps its place unless a callee
        has to move ahead of it.

    Notes:
        Tarjan's algorithm, iterative, over the keys in their given
        order and each key's callees in the same order: every key and
        edge is visited once, and a component is placed when it is
        finished, after every component it reaches.
    """
    index_of = {k: i for i, k in enumerate(keys)}
    succ = {k: sorted((c for c in edges.get(k) or () if c in index_of
                       and c != k), key=index_of.__getitem__)
            for k in keys}
    index: dict = {}
    low: dict = {}
    stack: list = []
    on_stack: set = set()
    order: list = []
    counter = 0
    for root in keys:
        if root in index:
            continue
        work = [(root, 0)]
        while work:
            node, i = work.pop()
            if i == 0:
                index[node] = low[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            callees = succ[node]
            if i < len(callees):
                work.append((node, i + 1))
                nxt = callees[i]
                if nxt not in index:
                    work.append((nxt, 0))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
                continue
            if low[node] == index[node]:
                component = []
                while True:
                    k = stack.pop()
                    on_stack.discard(k)
                    component.append(k)
                    if k == node:
                        break
                order.extend(sorted(component, key=index_of.__getitem__))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
    return order


def _call_edges(keys: list, root: str, skip=(),
                verified: "dict | None" = None) -> dict:
    """Intent:
        `{key: callee keys}` for the swept `keys`: the swept functions
        each one calls, directly or through functions that are not swept
        themselves, and every swept method of a class it reads. A key
        with a record is read from the dependencies the record stores,
        their reach included, so nothing is resolved for it; a key with
        none is read from its dependency edges
        (`inventory.dependency_edges`), followed through each callee that
        is not swept and sits in a swept key's package, each function read
        once. A key that does not
        resolve has none.

    Notes:
        The order only decides which records a run writes first; the
        chain lines are settled against the completed store after every
        record is written, so a stored edge that is out of date costs
        order, never a verdict.
    """
    from .conjecture import _resolve_func_ref
    from .inventory import dependency_edges
    swept = set(keys)
    # a callee is followed only inside the swept keys' own packages
    packages = {k.split(".")[0] for k in keys}
    read_edges: dict = {}

    def edges_of(key: str) -> list:
        if key not in read_edges:
            read_edges[key] = []
            try:
                fn = _resolve_func_ref(key, root=root)
                read_edges[key] = dependency_edges(fn) if fn is not None else []
            except Exception:
                read_edges[key] = []
        return read_edges[key]

    def swept_of(callee: str, kind: str) -> set:
        if kind == "class":
            return {k for k in swept if k.startswith(callee + ".")}
        return {callee} if callee in swept else set()

    out: dict = {}
    for key in keys:
        if key in skip:
            continue
        stored = (verified or {}).get(key)
        if stored is not None:
            found: set = set()
            for d in (stored.get("entry") or {}).get("dependencies") or []:
                for e in [d, *(d.get("reaches") or [])]:
                    if e.get("key") and e.get("kind") in ("function", "class"):
                        found |= swept_of(e["key"], e["kind"])
            out[key] = found - {key}
            continue
        found = set()
        seen = {key}
        todo = [key]
        while todo:
            for callee, kind in edges_of(todo.pop()):
                if not callee or callee in seen:
                    continue
                seen.add(callee)
                hit = swept_of(callee, kind or "")
                found |= hit
                if kind == "function" and not hit \
                        and callee.split(".")[0] in packages:
                    todo.append(callee)
        out[key] = found - {key}
    return out


def _premise_order(keys: list, premise_rows: dict) -> tuple:
    """Intent:
        `(order, cycles)`: `keys` arranged so a function is adjudicated
        after every function its claims' verdict premises name
        (`assuming pkg.fn.claim holds`), and, per key, the premise
        references its claims make into a premise cycle that runs
        across functions.

    Notes:
        `premise_rows` maps a key to `_premise_rows`' pairs. A reference
        is `<key>.<claim>` for another swept key, or a bare sibling
        name; a key outside `keys` orders nothing. Order is stable: a
        key keeps its place relative to its peers unless a prerequisite
        has to move ahead of it.

        Cycles are found between claims, not functions. A claim is in
        a cross-function cycle when its premises lead back to itself
        through a claim of another function, and a claim resting on
        such a claim is caught by it too, as within one function.
        `cycles[key]` is the set of references the claims of `key`
        make into that set.
    """
    swept = set(keys)
    edges: dict = {}
    for key in keys:
        for name, refs in premise_rows.get(key) or []:
            node = edges.setdefault((key, name), {})
            for ref in refs:
                head, _, claim_name = ref.rpartition(".")
                hit = ((head, claim_name) if head in swept
                       else (key, ref) if not head else None)
                if hit is not None and hit != (key, name):
                    node[ref] = hit

    after: dict = {key: [] for key in keys}
    for (key, _name), refs in edges.items():
        for head, _claim in refs.values():
            if head != key and head not in after[key]:
                after[key].append(head)
    order: list = []
    placed: set = set()
    visiting: set = set()

    def visit(key: str) -> None:
        if key in placed or key in visiting:
            return
        visiting.add(key)
        for head in after[key]:
            visit(head)
        visiting.discard(key)
        placed.add(key)
        order.append(key)

    for key in keys:
        visit(key)

    reaches = {node: _reach_of(node, edges) for node in edges}
    caught = {node for node, reach in reaches.items()
              if any(other[0] != node[0] and node in reaches.get(other, ())
                     for other in reach)}
    changed = True
    while changed:
        changed = False
        for node, refs in edges.items():
            if node not in caught and any(h in caught
                                          for h in refs.values()):
                caught.add(node)
                changed = True
    cycles: dict = {}
    for (key, name), refs in edges.items():
        if (key, name) not in caught:
            continue
        for ref, hit in refs.items():
            if hit in caught:
                cycles.setdefault(key, set()).add(ref)
    return order, cycles


def problems_text(problems: list) -> str:
    """Intent:
        A record's problems as the sweep line prints them after `<-`:
        joined by `; `, unless one runs over several lines (its options,
        a command), when each problem and each of its lines starts its
        own line, indented, so a command is always the last thing on its
        line.
    """
    if not any("\n" in p for p in problems):
        return "; ".join(problems)
    first, *rest = "\n".join(problems).splitlines()
    return "\n".join([first, *(f"       {line}" for line in rest)])


def _verify_sweep(root: str = ".", *, all: bool = False,
                  strict: bool = True,
                  trials_scale: float = 1.0,
                  only: "list | None" = None,
                  files: "list | None" = None) -> VerifyResult:
    """Intent:
        The sweep body of `verify_project`, which shields it from the
        per-key state-dependence warning chatter.

    Notes:
        Each key is processed under a guard: an `Exception` raised for
        one key (a `RecursionError` included) fails that key alone, puts
        back the record it had before the run and drops what the run
        gathered for it, and the sweep goes on. `MemoryError`,
        `KeyboardInterrupt`, `SystemExit` and the wall-clock alarm end
        the run, after the guard puts back the key's record the same
        way.
    """
    from . import analyze, check
    from .compendium import external_premises as _external_premises
    from .compendium import install as _install_compendium
    from .compendium import load_library_claims
    from . import compendium as _compendium
    _compendium._QUIET["on"] = True
    try:
        _install_compendium(root)
    finally:
        _compendium._QUIET["on"] = False
    library_claims = load_library_claims(root)
    stub_premises = _external_premises(root, library_claims=library_claims)
    from .conjecture import CanonicalTextError, InvalidConjecture, _resolve_func_ref
    from .inventory import chain_moved, function_dependencies
    from .spec import (_dependency_state, dependencies_current_probe,
                       entry_claims, load_declared, load_verified,
                       record as write_record, write_yaml)

    out = VerifyResult()
    for lkey, row, where, reason in _compendium.unregistered_project_rows():
        if not reason.startswith("the statement does not parse"):
            # a row that does not parse is named by its key's failure
            out.lines.append(f"note {lkey}: row {row!r} of {where} "
                             f"registers no region, so it guards no "
                             f"call: {reason}")
    # claims whose record differs from what is written only because the
    # canonical text moved in one release, reported once for the run
    release_moved: list = []
    # claims whose record differs only in how an earlier release quoted
    # a string literal in the stored text, reported once for the run
    quoting_moved: list = []
    # claims whose record differs only in an earlier release writing a
    # negated relation without its parentheses, reported once for the run
    negation_moved: list = []
    # claims whose record differs only in an earlier release's stored
    # text not keeping a missing value the claim names beside an
    # interval or a named type, reported once for the run
    named_moved: list = []
    # per key, the claims whose record row stores a statement that does
    # not parse: each is adjudicated again and its row rewritten
    stale_rows: dict = {}
    from .spec import foreign_grammar_warnings
    out.lines.extend(foreign_grammar_warnings(root))
    from .compendium import own_package_compendium_files
    for where, library in own_package_compendium_files(root):
        out.lines.append(
            f"note {where}: `compendium: {library}` names this project's "
            f"own package, so the file is ignored; its claims are the "
            f"project's own, stated in its ordinary claims files")
    integrity_warned: set = set()
    # the functions this sweep found changed since their record
    invalidated_keys: set = set()
    from .auth import acceptance_policy_problems, load_policy
    from .locks import load_locks, lock_state
    policy = load_policy(root)
    locks = load_locks(root)
    verified = load_verified(root)
    declared = {key: info for key, info in load_declared(root).items()
                if not _defines_only((info or {}).get("entry"))}
    from .spec import unreadable_verified
    broken = unreadable_verified(root)
    # the library functions this project calls or rests a premise on
    # join the population with their library claims, so each is
    # adjudicated against the installed library; project-declared keys
    # keep their own entry
    heads: set = set()
    library = _library_population(root, verified, declared, library_claims,
                                  heads)
    out.lines.extend(_out_of_range_notes(root, heads))
    # a project's own compendium file is adjudicated in full: each of
    # its keys is a library key
    for lkey in declared:
        info = library_claims.get(lkey)
        if info is not None and not info.get("bundled"):
            library.setdefault(lkey, info["source"])
    for lkey in sorted(library):
        info = library_claims.get(lkey) or {}
        by_file: dict = {}
        for gone in info.get("replaced") or []:
            by_file.setdefault(gone["source"], []).extend(gone["rows"])
        for where, rows in by_file.items():
            out.lines.append(
                f"note {lkey}: the project replaces the bundled "
                f"row{'s' if len(rows) != 1 else ''} {', '.join(rows)} of "
                f"{where}; the other bundled rows still apply")
        present = {c.get("name") for c in info.get("entry", {})
                   .get("claims") or [] if isinstance(c, dict)}
        for conflict in info.get("conflicts") or []:
            if conflict["name"] not in present:
                sides = "; ".join(f"{r['statement']!r} ({r['source']})"
                                  for r in conflict["rows"])
                out.lines.append(
                    f"note {lkey}: rows named {conflict['name']!r} conflict, "
                    f"{sides}; neither is checked or used as a premise")
    for lkey in library:
        if lkey not in declared:
            info = library_claims[lkey]
            declared[lkey] = {"entry": copy.deepcopy(info["entry"]),
                              "source": info["source"]}
    # a claims file named up front: every entry in it is adjudicated,
    # a library's whether or not the project calls it
    eager: set = set()
    for path in files or []:
        entries, is_library, notes = claims_file_entries(
            path, root, library_claims)
        out.lines.extend(notes)
        for fkey, info in entries.items():
            eager.add(fkey)
            if is_library:
                library.setdefault(fkey, info["source"])
            if fkey not in declared:
                declared[fkey] = {"entry": copy.deepcopy(info["entry"]),
                                  "source": info["source"]}
    if files is not None:
        only = list(only or []) + sorted(eager)
        if not only:
            return out
    # a library key recorded here whose rows no claims file states for
    # the installed library any more (its file left its range, or is
    # gone): the record is kept as it is, never re-adjudicated as if the
    # library function were the project's own
    from .compendium import is_library_record
    kept_records = False
    for key in sorted(set(verified) - set(declared) - set(broken)):
        entry = (verified[key] or {}).get("entry") or {}
        if key in library_claims or not is_library_record(entry):
            continue
        verified = {k: v for k, v in verified.items() if k != key}
        out.lines.append(_no_applicable_file_note(key, entry, root))
        kept_records = True
    # library keys first, so a premise resting on one sees the verdict
    # this run records for it
    keys = sorted(set(verified) | set(declared) | set(broken),
                  key=lambda k: (k not in library, k))
    # a function can be locked before it has any record or claims; its
    # lock is still checked
    lock_only = sorted(set(locks) - set(keys))
    if only:
        want = set(only)
        keys = [k for k in keys if k in want]
        lock_only = [k for k in lock_only if k in want]
    if not keys and not lock_only:
        out.nothing_declared = not kept_records
        return out
    # a function is adjudicated after the functions its claims'
    # premises name, and a key some later key rests on refreshes the
    # premises after its record is written
    premise_rows = {key: _premise_rows(key, root, declared, verified)
                    for key in keys if key not in broken}
    # a key's defining key is read again in each sweep
    from .spec import _CANONICAL
    _CANONICAL.clear()
    # a function is adjudicated after its callees, so its chain reads
    # their records from this run
    keys = call_order(keys, _call_edges(keys, root, broken, verified))
    keys, premise_cycles = _premise_order(keys, premise_rows)
    claimed_keys = set(declared) | set(library)
    prerequisite_keys = {ref.rpartition(".")[0]
                         for rows in premise_rows.values()
                         for _name, refs in rows for ref in refs}

    # phase 1: freshness + adjudication + record writes. Gating waits
    # until every record is written (see the docstring note).
    lock_messages: dict = {}   # key -> the tripped-lock failure line
    for key in lock_only:
        fn = _resolve_func_ref(key, root=root)
        if fn is None:
            msg = (f"{key}: locked, but no function of that name resolves; "
                   f"restore it, or a human runs: mathema unlock {key}")
        elif lock_state(key, (form := analyze(fn).form), locks,
                        {}) == "changed":
            lk = locks.get(key) or {}
            msg = (f"{key}: locked at form {namespaced_form(lk.get('form'))} but the code "
                   f"is now {form}; there is no record to "
                   f"compare. Restore the function, or a human runs: "
                   f"mathema unlock {key}")
        else:
            continue
        out.problems.append(msg)
        out.lines.append(f"FAIL {msg}")
        out.keys.append({"key": key, "why": "locked-changed",
                         "passed": False, "problems": [msg],
                         "integrity_mismatch": False, "counts": {},
                         "claims": []})
    key_problems: dict = {}   # key -> failure lines raised outside the gate
    # key -> claim name -> the pending re-authored text, for the rows
    supersessions: dict = {}
    # key -> {claim name: new grammar} for a claim verified under
    # mathema that now declares another grammar
    grammar_changes: dict = {}
    # an orphan record (its key no longer resolves) whose form hash
    # matches a function with no record: old key -> new keys, and the
    # reverse, so both sides of a likely move name the rename remedy
    from .moved import find_moved, rename_command
    moved = find_moved(root, {k: v for k, v in verified.items()
                              if k not in broken}, declared,
                       lambda k: _resolve_func_ref(k, root=root))
    moved_here: dict = {}
    for old_key, new_keys in moved.items():
        for new_key in new_keys:
            moved_here.setdefault(new_key, []).append(old_key)

    def _fail(key: str, msg: str) -> None:
        out.problems.append(msg)
        out.lines.append(f"FAIL {msg}")
        key_problems.setdefault(key, []).append(msg)

    # per key re-adjudicated this run, the record file it writes and
    # that file's bytes before the run (None when it had none), so a key
    # whose processing raises after the write gets its prior record back
    prior_records: dict = {}
    # per key, the earlier record rows of claims mathema could not store
    # this run, kept on disk as they were and unchecked
    unchecked_rows: dict = {}
    # per key, the claims whose stored text an earlier release wrote for
    # two claims: claim name -> the row's stored statement and verdict
    ambiguous_rows: dict = {}

    def _drop_key_state(key: str) -> None:
        invalidated_keys.discard(key)
        supersessions.pop(key, None)
        grammar_changes.pop(key, None)
        release_moved[:] = [m for m in release_moved if m[0] != key]
        quoting_moved[:] = [m for m in quoting_moved if m[0] != key]
        negation_moved[:] = [m for m in negation_moved if m[0] != key]
        named_moved[:] = [m for m in named_moved if m[0] != key]
        stale_rows.pop(key, None)
        unchecked_rows.pop(key, None)
        ambiguous_rows.pop(key, None)

    pending: list = []   # (key, why, claims_for_gate, rec_or_none,
                         #  deps, accepted, unresolved, source_line)
    for key in keys:
        record_written = False
        try:
            if key in broken:
                # a record that does not read is never re-adjudicated or
                # written over: that would replace the history it holds
                # with a fresh record. The key fails and names the repair.
                src, reason = broken[key]["source"], broken[key]["reason"]
                _fail(key, f"{key}: the verified record {src} {reason}; "
                           f"nothing was checked or written for this key. "
                           f"Repair it (after a merge, keep every discoveries, "
                           f"historical and superseded row from both sides), "
                           f"or restore it with `git restore {src}`, and "
                           f"re-run verify")
                out.keys.append({"key": key, "why": "unreadable-record",
                                 "passed": False,
                                 "problems": list(key_problems[key]),
                                 "counts": {}, "claims": []})
                continue
            # the freshness baseline comes from the verified layer alone; a
            # declared entry (claims/*.yaml, claimspec.yaml, ...) never
            # carries an identity, so it must never be read for this
            verified_info = verified.get(key)
            verified_entry = verified_info["entry"] if verified_info else {}
            # the CI half of the acceptance policy: a standing acceptance
            # the policy would refuse to write today fails the sweep, so an
            # unverified sign-off cannot ride in through the record file
            for msg in acceptance_policy_problems(key, verified_entry, policy):
                _fail(key, msg)
            from .acceptance import unaccepted_retirements
            for section, name in unaccepted_retirements(verified_entry):
                _fail(key, f"{key}: the {section} row {name!r} carries no "
                           f"acceptance, and only `mathema accept` retires a "
                           f"claim, so it retires nothing; remove the row, or "
                           f"accept the claim: mathema accept {key} "
                           f"{name} --as ...")
            recorded_form = (verified_entry.get("identity") or {}).get("form")
            declared_info = declared.get(key)
            source = (declared_info or verified_info)["source"]
            fn = _resolve_func_ref(key, root=root)
            if fn is None and key in eager and key in library:
                out.lines.append(f"note {key}: not importable from the "
                                 f"installed library; nothing checked")
                continue
            if fn is None:
                from .compendium import is_library_record
                if is_library_record(verified_entry):
                    # a compendium key whose library is not importable
                    # here: testimony, never a sweep failure. Its rows
                    # still resolve premises at their recorded verdicts;
                    # adjudicating them again needs the library.
                    out.lines.append(
                        f"note {key}: library claims only, the library is "
                        f"not importable here; accept rows --as trusted, or "
                        f"install the library for verify to check them")
                    continue
                msg = f"{key}: cannot resolve to a live function"
                out.problems.append(msg)
                line = (f"FAIL {key}: cannot resolve to a live function "
                        f"(declared in {source})")
                failure = _import_failure(key, root)
                if failure:
                    line += f"; {failure}"
                row = {"key": key, "why": "unresolvable", "passed": False,
                       "problems": ["cannot resolve to a live function"],
                       "counts": {}, "claims": []}
                if key in moved:
                    remedies = [rename_command(n, key) for n in moved[key]]
                    line += (f"; its form hash matches "
                             f"{', '.join(moved[key])}, which has no record. "
                             f"If it moved, a human keeps its history with: "
                             + " (or) ".join(remedies))
                    row["moved_to"] = list(moved[key])
                    row["remedy"] = remedies
                out.lines.append(line)
                # never reaches `pending`, so it gets its own structured
                # entry, nothing may be visible in prose alone
                out.keys.append(row)
                continue
            if key in moved_here and not verified_entry:
                # a fresh record here would start the history over while the
                # orphan still holds it; nothing is adjudicated or written
                # for this key until a human renames the record or removes
                # the orphan
                remedies = [rename_command(key, o) for o in moved_here[key]]
                _fail(key, f"{key}: no record yet, and its form hash matches "
                           f"the orphan record {', '.join(moved_here[key])}; "
                           f"nothing was checked or written for this key. "
                           f"If it moved, a human keeps its history with: "
                           + " (or) ".join(remedies)
                           + "; if it is a different function, remove the "
                             "orphan record instead")
                out.keys.append({"key": key, "why": "moved-pending",
                                 "passed": False,
                                 "problems": list(key_problems[key]),
                                 "moved_from": list(moved_here[key]),
                                 "remedy": remedies,
                                 "counts": {}, "claims": []})
                continue
            # file-declared claims win per claim name over decorator/
            # docstring claims on the live function (spec.declare()/
            # authoring.py's three-surface precedence), merge before
            # adjudicating or fingerprinting, so both see the same,
            # complete claim set
            from .spec import integrity_diagnosis, integrity_matches
            if integrity_matches(verified_entry) is False:
                integrity_warned.add(key)
                diagnosis = integrity_diagnosis(key, verified_entry, root)
                if policy.get("require_verification"):
                    # under a policy that requires human-verified sign-offs
                    # the record's own contents are part of the evidence,
                    # so a mismatch fails the sweep rather than warning
                    _fail(key, diagnosis.replace("WARN ", "", 1)
                          + " This project's policy requires verification, "
                            "so the mismatch fails the run.")
                else:
                    out.lines.append(diagnosis)
            file_entry = declared_info["entry"] if declared_info else {}
            # a record the running version cannot parse (a claim whose
            # statement no longer reads as a law) is a per-key finding
            # with a named remedy, never a sweep-wide abort: the store
            # is committed evidence, and every other key still deserves
            # its verdict
            try:
                from .sync import claim_conflicts
                _conflicts = claim_conflicts(fn, file_entry, verified_entry or None)
                for conflict in _conflicts:
                    if conflict.get("kind") == "release-move":
                        moves = conflict.get("moved") or ()
                        if "literal-quoting" in moves:
                            quoting_moved.append((key, conflict["claim"]))
                        if "not-parentheses" in moves:
                            negation_moved.append((key, conflict["claim"]))
                        if "named-missing-value" in moves:
                            named_moved.append((key, conflict["claim"]))
                        if not moves:
                            release_moved.append((key, conflict["claim"]))
                        continue
                    if conflict.get("kind") == "ambiguous-text":
                        ambiguous_rows.setdefault(key, {})[conflict["claim"]] = {
                            "statement": conflict.get("verified"),
                            "verdict": conflict.get("verdict")}
                        out.lines.append(ambiguous_text_note(key, conflict))
                        continue
                    if conflict.get("kind") == "canonical-text-defect":
                        # reported with the claims `claims_now` leaves out
                        continue
                    if conflict.get("kind") == "unreadable-record":
                        stale_rows.setdefault(key, []).append(conflict["claim"])
                        # :draft
                        out.lines.append(
                            f"note {key}: the stored text of claim "
                            f"{conflict['claim']!r} could not be read and was "
                            f"replaced; the claim is checked again as written "
                            f"(it read: {conflict['verified']})")
                        continue
                    if conflict.get("kind") == "supersession":
                        supersessions.setdefault(key, {})[conflict["claim"]] = \
                            conflict["authored"]
                        msg = (f"{key}: claim {conflict['claim']!r} was "
                               f"re-authored but is already verified, the "
                               f"verified version is the one checked; to adopt the "
                               f"change, run: mathema accept {key} "
                               f"{conflict['claim']} --as superseded")
                    else:
                        msg = (f"{key}: claim {conflict['claim']!r} differs "
                               f"between the docstring and the declared file, and "
                               f"neither version is checked until it is "
                               f"resolved; to resolve it, run: mathema docsync")
                    _fail(key, msg)
                # a claim whose two surfaces disagree has no single meaning
                # to record, so neither version is adjudicated or written
                withheld = {c["claim"] for c in _conflicts
                            if c.get("kind") == "authoring"}
                now = claims_now(key, fn, file_entry, verified_entry,
                                 _conflicts, (declared_info or {}).get("source"))
                retired_notes = now["retired_notes"]
                out.lines.extend(retired_notes)
                out.lines.extend(domain_escape_notes(key, now["claims"]))
                retired_noted = {ln.split("'")[1] for ln in retired_notes}
                entry_grammar = now["grammar"]
                current_claims = now["claims"]
                kept_rows = []
                for claim_name, error in now["unreadable"]:
                    source = (declared_info or {}).get("source")
                    msg = unparseable_claim_message(
                        key, claim_name, source, error,
                        location=claim_location(root, source, key, claim_name)
                        if isinstance(error, CanonicalTextError) else None)
                    if isinstance(error, CanonicalTextError):
                        kept_rows.append(claim_name)
                    if not isinstance(error, CanonicalTextError):
                        # a claim mathema cannot render is mathema's defect,
                        # not one the author fixes on an authoring surface
                        out.authoring_errors.append(msg)
                        out.problems.append(msg)
                        out.lines.append(f"FAIL {msg}")
                    else:
                        _fail(key, msg)
                if kept_rows:
                    unchecked_rows[key] = [
                        r for r in (verified_entry or {}).get("claims") or []
                        if isinstance(r, dict) and r.get("name") in kept_rows]
                merged_entry = now["entry"]
                out.grammars_seen.update(c.get("grammar", entry_grammar)
                                         for c in current_claims)
                current_fp = now["fingerprint"]
            except CanonicalTextError as e:
                # mathema cannot write a claim's stored text: its defect, and
                # the record is left as it was
                source = (declared_info or {}).get("source")
                name = getattr(e, "claim_name", None) or "a claim"
                msg = canonical_text_defect_message(
                    key, name, source, e, claim_location(root, source, key, name))
                out.problems.append(msg)
                out.lines.append(f"FAIL {msg}")
                out.keys.append({"key": key, "why": "canonical-text-defect",
                                 "passed": False, "problems": [msg],
                                 "counts": {}, "claims": []})
                continue
            except InvalidConjecture as e:
                if _record_has_unreadable_claim(verified_entry):
                    from .spec import record_file_name
                    msg = (f"{key}: a claim in this function's verified "
                           f"record does not parse under the current "
                           f"grammar ({e}); rebuild the record: delete "
                           f".mathema/verified/{record_file_name(key)} and "
                           f"re-run verify")
                elif _docstring_claims_fail(fn):
                    # the message names the claim, the docstring and fn
                    msg = f"{key}: {e}; correct it there and re-run verify"
                    out.authoring_errors.append(msg)
                else:
                    where = ((declared_info or {}).get("source")
                             or "its docstring or claims file")
                    bad = _unparseable_claim_name(
                        (declared_info or {}).get("entry") or {})
                    which = f"the claim {bad!r}" if bad else "a claim"
                    msg = (f"{key}: {which} declared in {where} does not "
                           f"parse ({e}); correct it there and re-run verify")
                    out.authoring_errors.append(msg)
                out.problems.append(msg)
                out.lines.append(f"FAIL {msg}")
                out.keys.append({"key": key, "why": "unreadable-record",
                                 "passed": False, "problems": [msg],
                                 "counts": {}, "claims": []})
                continue
            recorded_fp = (verified_entry.get("identity") or {}).get(
                "claims_fingerprint")
            facts_now = analyze(fn)
            state = lock_state(key, facts_now.form, locks, verified_entry)
            if state == "changed":
                # the lock's whole point: the record is left exactly as it
                # was (no re-adjudication, no baseline drift onto code a
                # human never sanctioned), and the run fails naming the
                # remedy. Restoring the function, or a human unlocking,
                # are the two ways forward.
                lk = locks.get(key) or {}
                msg = (f"{key}: locked at form {namespaced_form(lk.get('form'))} but the code "
                       f"is now {facts_now.form}; the record is unchanged. "
                       f"Restore the function, or a human runs: "
                       f"mathema unlock {key}")
                out.problems.append(msg)
                lock_messages[key] = msg
                stored = verified_entry.get("claims") or []
                pending.append((key, "locked-changed", stored, None, None,
                                _risk_state(verified_entry), (),
                                verified_info))
                continue
            if state in ("removed-outside", "moved-outside"):
                # the meta entry no longer matches the record's lock stamp
                # without `mathema unlock` having run. The record, stamp
                # included, is left exactly as it was, so the finding
                # stands on every sweep until the lock is put right.
                if state == "removed-outside":
                    msg = (f"{key}: the verified record carries a lock stamp "
                           f"but .mathema/meta/locks.yaml has no entry; a "
                           f"lock is only removed by a human running "
                           f"`mathema unlock {key}` (restore the entry, or "
                           f"unlock properly)")
                else:
                    stamped = (verified_entry.get("locked") or {}).get("form")
                    lk = locks.get(key) or {}
                    msg = (f"{key}: .mathema/meta/locks.yaml pins form "
                           f"{namespaced_form(lk.get('form'))} but the record was locked at "
                           f"{namespaced_form(stamped)}; the lock was moved without `mathema "
                           f"unlock {key}`, and the record is unchanged "
                           f"(restore the entry, or a human unlocks and "
                           f"re-locks)")
                out.problems.append(msg)
                lock_messages[key] = msg
                pending.append((key, "lock-" + state,
                                verified_entry.get("claims") or [], None, None,
                                _risk_state(verified_entry), (),
                                verified_info))
                continue
            from .compendium import premise_state as _premise_state
            premise_now = _premise_state(current_claims, stub_premises)
            recorded_premises = (verified_entry.get("meta") or {}).get(
                "mathema.premise_state")
            defaults_moved = _defaults_moved(fn, merged_entry, verified_entry)
            from .definitions import definition_state
            try:
                definitions_now = definition_state(fn, facts_now, root)
            except TimeoutError:
                raise
            except Exception:
                definitions_now = {}
            definitions_moved = definitions_now != ((verified_entry.get("meta")
                                                     or {}).get(
                "mathema.definition_rows") or {})
            pinf_moved = _pseudo_infinity_moved(fn, facts_now, merged_entry,
                                                verified_entry)
            version_moved = (_library_version_moved(merged_entry, verified_entry)
                             if key in library else None)
            body_moved = _provenance_moved(facts_now, verified_entry)
            language_moved = _language_definition_moved(fn, merged_entry, verified_entry)
            from .spec import recorded_claims_fingerprint
            recorded_now = recorded_claims_fingerprint(verified_entry, fn)
            # the record holds the claims as written, made under an
            # earlier reasoning version, or differs from them only in a
            # spelling an earlier release wrote: only the reasoning version moved
            spelled_earlier = any(k == key for k, _c in
                                  release_moved + quoting_moved + negation_moved
                                  + named_moved)
            from .spec import recorded_claims
            same_names = ({c.get("name") for c in recorded_claims(verified_entry)}
                          == {c.get("name") for c in current_claims})
            reasoning_moved = recorded_fp != current_fp and (
                recorded_now == current_fp
                or (spelled_earlier and same_names
                    and not supersessions.get(key)))
            is_fresh = (bool(recorded_form) and same_form(facts_now.form, recorded_form)
                        and recorded_fp == current_fp and not defaults_moved
                        and version_moved is None and body_moved is None
                        and language_moved is None
                        and not pinf_moved and not definitions_moved
                        and not stale_rows.get(key)
                        and (premise_now == (recorded_premises or {})
                             if premise_now or recorded_premises else True))
            deps_now = _with_reached_constants(
                fn, function_dependencies(fn, facts_now)) if is_fresh else None
            dependency_changed = is_fresh and any(
                _dependency_state(d, verified) == "invalidated"
                for d in deps_now or [])
            if is_fresh and not dependency_changed:
                # a callee's form stored when this record was adjudicated
                # against the callee's live form: a change re-adjudicates
                # whether or not the callee has a record of its own
                stored_forms = {d.get("key"): d.get("form") for d in
                                verified_entry.get("dependencies") or []
                                if d.get("kind") == "function"
                                and d.get("key") and d.get("form")}
                dependency_changed = any(
                    d.get("key") in stored_forms and d.get("form")
                    and not same_form(d.get("form"), stored_forms[d.get("key")])
                    for d in deps_now or [] if d.get("kind") == "function")
            if is_fresh and not dependency_changed:
                dependency_changed = chain_moved(
                    verified_entry.get("dependencies") or [], deps_now or [],
                    first_listed_moves=False)
            if is_fresh and not dependency_changed:
                # a callee's body provenance stored when this record was
                # adjudicated against the callee's live one: a body that
                # moved under the same form re-adjudicates too
                from .koine.facts import provenance_change
                stored_bodies = {d.get("key"): d.get("provenance") for d in
                                 verified_entry.get("dependencies") or []
                                 if d.get("kind") == "function" and d.get("key")}
                dependency_changed = any(
                    d.get("key") in stored_bodies
                    and provenance_change(d.get("provenance"),
                                          stored_bodies[d.get("key")]) is not None
                    for d in deps_now or [] if d.get("kind") == "function")
            newly_read = False
            if is_fresh and not dependency_changed \
                    and _dependency_keys(verified_entry.get("dependencies")) \
                    != _dependency_keys(deps_now):
                # a dependency dropped or replaced (a callee swapped behind
                # the same name) is a change; dependencies this release
                # reads for the first time, with nothing dropped, are not
                newly_read = _only_newly_read(verified_entry, fn, facts_now)
                dependency_changed = not newly_read
            if is_fresh and not dependency_changed:
                # a module-level constant is compared by VALUE against this
                # record's own stored dependency entry, the form hash
                # cannot see a global change, so this check is what keeps
                # an inlined constant honest
                stored_deps = {d.get("name"): d for d in
                               verified_entry.get("dependencies") or []
                               if d.get("kind") == "constant"}
                live_consts = {d["name"]: d for d in deps_now or []
                               if d.get("kind") == "constant"}
                dependency_changed = (set(stored_deps) != set(live_consts)
                                      or any(stored_deps[n].get("value")
                                             != live_consts[n].get("value")
                                             for n in stored_deps))
                # a record written before the constants its callees read
                # were stored is adjudicated again, those constants first
                # read rather than changed
                constants_first_read = dependency_changed and not any(
                    d.get("via") for d in stored_deps.values()) \
                    and set(stored_deps) <= set(live_consts) and not any(
                    n not in stored_deps
                    or stored_deps[n].get("value") != d.get("value")
                    for n, d in live_consts.items() if not d.get("via"))
            else:
                constants_first_read = False
            risk = _risk_state(verified_entry)

            # a key the user NAMED is always re-adjudicated: freshness is
            # an optimisation for a whole-store sweep, and silently
            # skipping the one key someone asked about is what made the
            # integrity warning's own remedy a no-op
            if is_fresh and not dependency_changed and not all and not only:
                out.fresh += 1
                _heal_concepts(key, fn, facts_now, merged_entry, verified_info,
                               root, write_yaml)
                # a lock set through the library (no CLI stamp) still
                # becomes tamper-evident at the next sweep: the record's
                # reflection is healed to match the meta entry, so the
                # fresh path cannot leave a lock invisible to the
                # removed-outside check
                # a record written before Python forms were namespaced is
                # re-hashed once: its bare forms gain `py:`
                if verified_info:
                    entry_now = verified_info["entry"]
                    healed = _namespace_python_forms(entry_now)
                    if newly_read and _dependencies_read_now(entry_now,
                                                             deps_now):
                        healed = True
                    from .inventory import RECEIVER_READING
                    if not (entry_now.get("meta") or {}).get(RECEIVER_READING):
                        # a record from an earlier release whose
                        # dependencies are the ones read now: from this
                        # pass on it is compared as this release writes
                        entry_now.setdefault("meta", {})[RECEIVER_READING] = True
                        healed = True
                    if state == "held":
                        lk = locks.get(key) or {}
                        want = {k: lk[k] for k in ("form", "at", "by") if k in lk}
                        if entry_now.get("locked") != want:
                            entry_now["locked"] = want
                            healed = True
                    if healed:
                        if key not in integrity_warned:
                            from .spec import integrity_checksum
                            entry_now.setdefault("identity", {})["integrity"] = \
                                integrity_checksum(entry_now)
                        write_yaml(os.path.join(root, verified_info["source"]),
                                   {key: entry_now},
                                   header=f"machine record; binds to form "
                                          f"{(entry_now.get('identity') or {}).get('form')}")
                stored = verified_entry.get("claims") or []
                pending.append((key, "fresh", stored, None, deps_now, risk,
                                (), verified_info))
                continue

            claims = entry_claims(merged_entry)
            # declared claims only: verify never adjudicates suggestions
            # (an empty declared set means no claims, not "go conjecture")
            from .spec import attach_recorded_pins
            attach_recorded_pins(claims, verified_entry or None)
            premises = stub_premises
            if premise_cycles.get(key):
                premises = {**stub_premises,
                            **{ref: {"cycle": True}
                               for ref in premise_cycles[key]}}
            rec = check(fn, claims=claims if claims else [],
                        trials_downscale=trials_scale,
                        known_premises=premises,
                        pseudo_infinity=merged_entry.get("pseudo_infinity"),
                        runtime_types=merged_entry.get("runtime_types"))
            rec.dependencies = _with_reached_constants(fn, rec.dependencies)
            rec.probes = [p for p in rec.probes
                          if getattr(p, "name", None) not in withheld]
            rec.probes, late_notes = _strip_retired_probes(
                key, rec.probes, verified_entry or {}, retired_noted)
            out.lines.extend(late_notes)
            out.lines.extend(_initially_falsified_hint(key, rec.probes,
                                                  verified_entry or {},
                                                  library.get(key)))
            _apply_declared_extras(rec, merged_entry)
            grammar_moved = _grammar_changes(rec.probes, verified_entry or {})
            if grammar_moved:
                grammar_changes[key] = grammar_moved
            rec.probes.append(dependencies_current_probe(rec.dependencies,
                                                         claimed=claimed_keys,
                                                         own=key,
                                                         root=root))
            from .transitions import REVERIFY_CAUSE, predates_form_scheme
            # :draft
            why = (REVERIFY_CAUSE if recorded_form
                   and predates_form_scheme(verified_entry or {})
                   else "constants its callees read first recorded"
                   if constants_first_read
                   else "dependency changed" if dependency_changed
                   else (f"library version changed ({version_moved[0]} to "
                         f"{version_moved[1]})") if version_moved is not None
                   and recorded_form
                   else "defaults changed" if defaults_moved
                   and same_form(facts_now.form, recorded_form)
                   and recorded_fp == current_fp
                   else "pseudo-infinity changed" if pinf_moved
                   and same_form(facts_now.form, recorded_form)
                   and recorded_fp == current_fp
                   else "definition rows changed" if definitions_moved
                   and same_form(facts_now.form, recorded_form)
                   and recorded_fp == current_fp
                   else f"{body_moved} changed" if body_moved
                   and same_form(facts_now.form, recorded_form)
                   and recorded_fp == current_fp
                   else language_moved if language_moved
                   and same_form(facts_now.form, recorded_form)
                   and recorded_fp == current_fp
                   else "forced (--all)" if all and is_fresh
                   else "targeted re-verify" if only and is_fresh
                   else "no baseline record" if not recorded_form
                   else "stored text unreadable" if stale_rows.get(key)
                   and same_form(facts_now.form, recorded_form)
                   and recorded_fp == current_fp
                   else "mathema's claim rules changed" if reasoning_moved
                   and same_form(facts_now.form, recorded_form)
                   else "claims changed" if same_form(facts_now.form, recorded_form)
                   else "form changed")
            rec.meta = {**(getattr(rec, "meta", None) or {}),
                        "mathema.premise_state": premise_now}
            if recorded_form and predates_form_scheme(verified_entry or {}):
                triggers = ["record-format"]
                rec.meta["mathema.invalidated_by"] = triggers
                invalidated_keys.add(key)
            elif recorded_form:
                triggers = _fired_triggers(
                    form=not same_form(facts_now.form, recorded_form),
                    claims=recorded_fp != current_fp and not reasoning_moved,
                    defaults=defaults_moved,
                    pseudo_infinity=pinf_moved, definitions=definitions_moved,
                    provenance=body_moved, library_version=version_moved,
                    premises=premise_now != (recorded_premises or {})
                    if premise_now or recorded_premises else False,
                    dependency=dependency_changed and not constants_first_read,
                    language_definition=language_moved)
                if reasoning_moved:
                    triggers.append("reasoning-version")
                if constants_first_read:
                    triggers.append("newly-read")
                stored_deps = verified_entry.get("dependencies")
                if not dependency_changed and _dependency_keys(stored_deps) \
                        != _dependency_keys(rec.dependencies) \
                        and _only_newly_read(verified_entry, fn, facts_now):
                    triggers.append("newly-read")
                rec.meta["mathema.invalidated_by"] = triggers
                if [t for t in triggers
                        if t not in ("reasoning-version", "newly-read")]:
                    invalidated_keys.add(key)
                roots = chain_moved(verified_entry.get("dependencies") or [],
                                    deps_now or []) if dependency_changed else []
                if roots:
                    rec.meta["mathema.chain_moved"] = roots
            else:
                # a first record is current by construction, and says so,
                # so a later run that finds nothing changed rewrites it
                # unmoved
                rec.meta["mathema.invalidated_by"] = []
            if definitions_now:
                rec.meta["mathema.definition_rows"] = definitions_now
            for probe in rec.probes:
                earlier = ambiguous_rows.get(key, {}).get(getattr(probe, "name", None))
                if earlier is not None:
                    # the row's earlier reading rides on the claim as
                    # written, for `mathema accept --as superseded`
                    probe.meta = {**(probe.meta or {}),
                                  "mathema.earlier_reading": earlier}
            prior_records[key] = _record_before(root, key)
            written = write_record(rec, key=key, root=root,
                                   claims=current_claims + [
                                       _unrewritten(r) for r in
                                       unchecked_rows.get(key, [])],
                                   declared_intent=merged_entry.get("intent"),
                                   grammar=entry_grammar, fn=fn,
                                   keep_rows=kept_rows)
            record_written = True
            _carry_recorded_verdicts(rec.probes, written, key)
            # the record just written carries each acceptance forward or
            # marks it stale (a changed form), so the gate reads the
            # accepted risk from it, never from the record it replaced
            risk = _risk_state(_entry_at(written, key))
            if key in library or key in prerequisite_keys:
                # this key's rows now resolve premises at their local verdict
                stub_premises = _external_premises(
                    root, library_claims=library_claims)
            pending.append((key, why, list(rec.probes), rec, rec.dependencies,
                            risk, rec.facts.unresolved, verified_info))
            out.adjudicated += 1
        except BaseException as exc:
            if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
                # the sweep ends; the key's record is put back first
                if key in prior_records:
                    _put_back(prior_records[key])
                raise
            _drop_key_state(key)
            restore_error = (_put_back(prior_records[key])
                             if record_written else None)
            msg = _key_crash_message(key, exc, "verifying it",
                                     written=record_written,
                                     restore_error=restore_error)
            _fail(key, msg)
            out.keys.append({"key": key, "why": "internal-error",
                             "passed": False,
                             "problems": list(key_problems[key]),
                             "counts": {}, "claims": []})

    # phase 2: every record is on disk, settle each key's
    # dependencies_current against the completed store, patching the
    # record where the verdict moved (the memoization rung's verdict
    # depends on the STORE, never on this function's own form)
    settled = load_verified(root)
    from .spec import integrity_checksum, resettle_history
    import datetime
    today = datetime.date.today().isoformat()
    for key, why, claims_for_gate, rec, deps, _accepted, _unres, vinfo in pending:
        try:
            if deps is None:
                continue
            stored_dc = next(
                (c for c in claims_for_gate
                 if _claim_fields(c)[0] == "dependencies_current"), None)
            if stored_dc is None:
                continue
            dc_now = dependencies_current_probe(deps, root=root,
                                                claimed=claimed_keys,
                                                own=key)
            _, old_verdict, old_meta, _ = _claim_fields(stored_dc)
            from .spec import CHAIN_STATE
            state_now = (dc_now.meta or {}).get(CHAIN_STATE)
            target = (vinfo["entry"] if isinstance(stored_dc, dict) and vinfo
                      else (settled.get(key) or {}).get("entry"))
            stamps_moved = target is not None and _restamp_freshness(target, root)
            if dc_now.verdict == old_verdict and not stamps_moved \
                    and (old_meta or {}).get(CHAIN_STATE) == state_now:
                continue
            # a callee with no record yet is no change along the chain
            moved_by = (["dependency-unrecorded"] if state_now == "pending"
                        else ["dependency"])
            if isinstance(stored_dc, dict):
                entry = vinfo["entry"] if vinfo else None
                if dc_now.verdict != old_verdict:
                    # a function the sweep left as it was, whose rung moved
                    # with the store: the move is from its stored verdict
                    resettle_history(
                        stored_dc, dc_now.verdict, moved_by,
                        before=old_verdict,
                        commit=((entry or {}).get("lineage") or {}).get("commit"),
                        at=today)
                stored_dc["verdict"] = dc_now.verdict
                stored_dc["note"] = dc_now.note
                stored_dc["sketch"] = dc_now.sketch
                stored_dc["counterexample"] = dc_now.counterexample
                stored_dc["meta"] = _with_chain_fields(stored_dc.get("meta"),
                                                       dc_now.meta)
                if entry is not None:
                    recorded_form = (entry.get("identity") or {}).get("form")
                    if key not in integrity_warned:
                        # restamp only a record that matched before this
                        # write, so settling never clears a mismatch
                        entry.setdefault("identity", {})["integrity"] = \
                            integrity_checksum(entry)
                    write_yaml(os.path.join(root, vinfo["source"]), {key: entry},
                               header=f"machine record; binds to form "
                                      f"{recorded_form}")
            else:
                stored_dc.verdict = dc_now.verdict
                stored_dc.note = dc_now.note
                stored_dc.sketch = dc_now.sketch
                stored_dc.counterexample = dc_now.counterexample
                entry = settled.get(key)
                if entry is not None:
                    for c in entry["entry"].get("claims") or []:
                        if c.get("name") == "dependencies_current":
                            if dc_now.verdict != old_verdict:
                                # the record this sweep wrote holds the
                                # rung's provisional move; the move is
                                # from the verdict before the run
                                stated = list((rec.meta or {}).get(
                                    "mathema.invalidated_by") or [])
                                resettle_history(
                                    c, dc_now.verdict,
                                    stated if _explains_a_chain_move(stated)
                                    else moved_by,
                                    chain_moved=(rec.meta or {}).get("mathema.chain_moved"),
                                    before=(c.get("meta") or {}).get(
                                        "mathema.previous_verdict") or old_verdict,
                                    commit=(entry["entry"].get("lineage") or {}).get("commit"),
                                    at=today)
                                stored_dc.meta = {**(stored_dc.meta or {}), **{
                                    k: v for k, v in (c.get("meta") or {}).items()
                                    if k in ("mathema.previous_verdict",
                                             "mathema.transitions")}}
                                if "mathema.transitions" not in (c.get("meta") or {}):
                                    (stored_dc.meta or {}).pop("mathema.transitions", None)
                            c["verdict"] = dc_now.verdict
                            c["note"] = dc_now.note
                            c["sketch"] = dc_now.sketch
                            c["counterexample"] = dc_now.counterexample
                            c["meta"] = _with_chain_fields(c.get("meta"),
                                                           dc_now.meta)
                    recorded_form = (entry["entry"].get("identity") or {}).get("form")
                    entry["entry"].setdefault("identity", {})["integrity"] = \
                        integrity_checksum(entry["entry"])
                    write_yaml(os.path.join(root, entry["source"]),
                               {key: entry["entry"]},
                               header=f"machine record; binds to form "
                                      f"{recorded_form}")
        except BaseException as exc:
            if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
                # the sweep ends; the key's record is put back first
                if key in prior_records:
                    _put_back(prior_records[key])
                raise
            _drop_key_state(key)
            restore_error = (_put_back(prior_records[key])
                             if key in prior_records else None)
            _fail(key, _key_crash_message(key, exc, "settling its dependencies",
                                          written=key in prior_records,
                                          restore_error=restore_error))

    # phase 3: gate every key through the one policy and render lines
    from .transitions import load_actions
    transition_actions = load_actions(root)
    for key, why, claims_for_gate, rec, deps, risk, unres, _vinfo in pending:
        accepted, lapsed_risk = risk
        is_library = key in library
        if is_library:
            # a library's missing-value posture is its compendium's own
            # policy rows; the rows mathema writes for a user function
            # are not asked of it
            claims_for_gate = [c for c in claims_for_gate
                               if not (_claim_fields(c)[2].get("mathema.policy")
                                       and _claim_fields(c)[2].get("mathema.surface")
                                       == "mathema")]
        # a library key gates like the project's own claims: a row
        # neither verified here nor accepted (`--as trusted`) fails.
        # The unresolved-global-name check is the one rule it skips:
        # that check reads the analysed body of the project's own
        # function, and a library's body is not what its rows are about
        report = gate(claims_for_gate, strict=strict,
                      accepted_risk=accepted, lapsed_risk=lapsed_risk,
                      unresolved=() if is_library else unres, key=key,
                      transition_actions=transition_actions)
        report.invalidated = int(key in invalidated_keys)
        hints = (_unsettled_library_hints(key, claims_for_gate)
                 if is_library and report.problems else [])
        standing = [
            f"{name} stays trusted at its accepted level ({verdict}): the "
            f"sweep could not settle it ({meta['mathema.trusted_unsettled']})"
            for name, verdict, meta, _n in map(_claim_fields, claims_for_gate)
            if meta.get("mathema.trusted_unsettled")]
        standing += [
            f"{name} trusted as: {verdict}, strongest evidence seen: "
            f"{meta['mathema.strongest_evidence']}"
            for name, verdict, meta, _n in map(_claim_fields, claims_for_gate)
            if meta.get("mathema.strongest_evidence")]
        state = "FAIL" if report.problems or key_problems.get(key) else "ok"
        if key in lock_messages:
            # the record is left as it was, so its counts describe code
            # that no longer exists: the row is the lock failure alone
            line = f"FAIL {lock_messages[key]}"
            if report.problems:
                line += "; " + "; ".join(report.problems)
        elif why == "fresh":
            line = f"{state:4} {key}: fresh"
            if is_library:
                line += f"; library claims from {library[key]}"
            line += _unaccounted_text(report)
            if report.owned:
                # accepted risk passes in every mode and is named in the row
                line += f"; {report.owned} accepted-risk claim(s)"
            if report.warnings:
                line += "; " + "; ".join(f"warning: {w}" for w in report.warnings)
            if report.problems:
                line += "; " + "; ".join(report.problems + hints)
        else:
            line = (f"{state:4} {key}: "
                    + (f"library claims from {library[key]}; "
                       if is_library else "")
                    + f"{why}; {summary_counts(report)}"
                    + _unaccounted_text(report))
            if report.foreign:
                grammars = sorted({_claim_fields(p)[2]
                                   ["mathema.foreign_grammar"]
                                   for p in report.foreign})
                line += (f", {len(report.foreign)} not this grammar "
                         f"({', '.join(grammars)})")
            standing += [f"warning: {w}" for w in report.warnings]
            if standing:
                line += "; " + "; ".join(standing)
            if report.problems:
                # a problem's options sit on their own lines, under it
                line += "  <- " + problems_text(report.problems + hints)
        out.problems.extend(f"{key}: {p}" for p in report.problems)
        first_line = len(out.lines)
        out.lines.append(line)
        # a definition row's corner finding: the library's computation
        # gave no value at a magnitude corner, and the row stands
        out.lines.extend(
            f"     note {name}: {meta[found]}"
            for name, _verdict, meta, _n in map(_claim_fields, claims_for_gate)
            for found in ("mathema.computation_finding",
                          "mathema.conditioning_finding")
            if meta.get(found))
        out.lines.extend(no_longer_applying_risk_notes(claims_for_gate, accepted))
        out.lines.extend(
            f"     warning: claim {name} of {key} was verified under "
            f"mathema; its grammar is now {grammar!r}, so mathema no "
            f"longer checks it"
            for name, grammar in grammar_changes.get(key, {}).items())
        if (why == "fresh" and state == "ok" and key not in lock_messages
                and not report.owned):
            out.quiet.update(range(first_line, len(out.lines)))
        out.keys.append({
            "key": key,
            "why": why,
            "passed": (not report.problems and key not in lock_messages
                       and not key_problems.get(key)),
            "problems": ([lock_messages[key]] if key in lock_messages
                         else []) + key_problems.get(key, [])
                        + list(report.problems),
            "integrity_mismatch": key in integrity_warned,
            "warnings": list(report.warnings),
            **({"library_claims": library[key]} if is_library else {}),
            "counts": {"proven": report.proven, "holds": report.holds,
                       "refuted": report.refuted,
                       "falsified": report.falsified,
                       "invalidated": report.invalidated,
                       "transitions": report.transitions,
                       "unknown": report.unknown,
                       "accepted_risk": report.owned,
                       "skipped": report.skipped,
                       "misspecified": report.misspecified,
                       "foreign_grammar": len(report.foreign)},
            # claim_row reads a live Probe or a stored claim dict alike,
            # so fresh and re-adjudicated keys serialize identically
            "claims": [_with_grammar_change(_with_supersession(
                           claim_row(c, accepted_risk=accepted), key,
                           supersessions.get(key, {})),
                           grammar_changes.get(key, {}))
                       for c in claims_for_gate]
                      + [_unchecked_row(r) for r in unchecked_rows.get(key, [])],
        })
    if release_moved:
        from .sync import IDENTITY_RELEASE
        out.lines.append(
            f"note: fingerprints move once in {IDENTITY_RELEASE}: the rendered "
            f"domain now states what it admits, so {len(release_moved)} "
            f"claim{'s' if len(release_moved) != 1 else ''} recorded by an "
            f"earlier release {'are' if len(release_moved) != 1 else 'is'} "
            f"re-recorded under the new text; nothing the author wrote "
            f"changed")
    if quoting_moved:
        out.lines.append(quoting_moved_note(len(quoting_moved)))
    if negation_moved:
        out.lines.append(negation_moved_note(len(negation_moved)))
    if named_moved:
        out.lines.append(named_moved_note(len(named_moved)))
    return out


def no_longer_applying_risk_notes(claims: list, accepted: frozenset) -> list:
    """Intent:
        One note per claim of `claims` whose accepted risk no longer
        applies: the claim has a risk acceptance in `accepted`, and its
        verdict now is proven or holds, so the acceptance stays in the
        record as history and is not counted as an accepted risk.
    """
    out = []
    for name, verdict, _meta, _n in map(_claim_fields, claims):
        if name in accepted and classify_verdict(verdict or "") in ("proven", "holds"):
            now = "holds" if classify_verdict(verdict) == "holds" else "is proven"
            # :draft
            out.append(f"     note: an earlier accepted risk on {name} no longer "
                       f"applies: the claim now {now}")
    return out


def ambiguous_text_note(key: str, conflict: dict,
                        command: str = "verify") -> str:
    """Intent:
        The warning for an `ambiguous-text` conflict of `key`: the
        stored text, the claim this release reads it as, the claim as
        written that an earlier release also wrote it for, what this
        `command` run does with the claim, and the remedy when the
        author edited the first claim into the second.
    """
    name = conflict["claim"]
    # :draft
    done = ("the claim is checked as written and re-recorded"
            if command == "verify" else
            "verify checks the claim as written and re-records it")
    # :draft
    return (f"warning {key}: claim {name!r}: the stored text "
            f"{conflict.get('verified')} is ambiguous: this release reads it "
            f"as {conflict.get('reads_as')}, and an earlier release wrote "
            f"the same text for the claim as written, "
            f"{conflict.get('authored')}. {done[0].upper()}{done[1:]}; if you "
            f"edited the claim from the first to the second, record the "
            f"edit with: mathema accept {key} {name} --as superseded; if you "
            f"did not, nothing needs doing")


#: the characters a domain escape most often names, by the words a
#: note uses for them
_CHARACTER_WORDS = {"\t": "a tab", "\n": "a newline",  # :draft
                    "\r": "a carriage return", "\x00": "a null character",
                    "\\": "a backslash", '"': "a double quote",
                    "'": "a single quote", " ": "a space"}


# :draft
def _named_character(ch: str) -> str:
    """Intent:
        One character in words with its code point: `a tab (U+0009)`,
        its Unicode name for another character that has one, else
        `the character U+XXXX`.
    """
    import unicodedata
    point = f"U+{ord(ch):04X}"
    words = _CHARACTER_WORDS.get(ch)
    if words is None:
        name = unicodedata.name(ch, "")
        if not name:
            return f"the character {point}"
        words = name.lower()
    return f"{words} ({point})"


# :draft
def _value_in_words(value: str) -> str:
    """Intent:
        A string value as a note shows it, so that no escape stands in
        for the character it names: a single printable character is
        quoted with its code point (`'A' (U+0041)`); otherwise each run
        of ordinary printable characters is quoted and every other
        character named (`'a', a tab (U+0009), 'b'`).
    """
    if len(value) == 1 and value.isprintable() and value not in _CHARACTER_WORDS:
        return f"{value!r} (U+{ord(value):04X})"
    parts: list = []
    run = ""
    for ch in value:
        if ch.isprintable() and ch not in _CHARACTER_WORDS:
            run += ch
            continue
        if run:
            parts.append(repr(run))
            run = ""
        parts.append(_named_character(ch))
    if run:
        parts.append(repr(run))
    return ", ".join(parts) if parts else "the empty string"


def _expression_reading(text: str) -> "str | None":
    """Intent:
        The value the text between a domain value's quotes, `text`, has
        as a Python string literal (its backslash escapes decoded), or
        None when no quoting of it reads as one.
    """
    import ast
    for quote in ('"', "'"):
        try:
            value = ast.literal_eval(f"{quote}{text}{quote}")
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, str):
            return value
    return None


def domain_escape_notes(key: str, claims: list) -> list:
    """Intent:
        One note per string member of a domain set in `claims` (claim
        dicts of `key`) that holds a backslash: the member is read as
        the text between its quotes, written, and the note says how
        that differs from the same text read as an expression literal.
        A member that reads the same both ways gets no note.
    """
    from .spec import _declared_conjecture
    from .sync import _set_strings
    out = []
    for c in claims:
        statement = c.get("statement") or c.get("law") or ""
        if "\\" not in statement:
            continue
        try:
            members = _set_strings(_declared_conjecture(c).domain)
        except Exception:
            continue
        for value in sorted({v for vs in members.values() for v in vs
                             if "\\" in v}):
            expression = _expression_reading(value)
            if expression == value:
                continue
            out.append(domain_escape_note(key, c.get("name") or statement,
                                          value, expression))
    return out


def domain_escape_note(key: str, claim_name: str, written: str,
                       expression: "str | None") -> str:
    """Intent:
        The note for a domain set member of claim `claim_name` whose
        text `written` holds a backslash: it is read as written, and as
        an expression literal the same text reads as `expression` (None
        when it does not read as one).
    """
    other = (f"as an expression literal the same text reads as "
             f"{_value_in_words(expression)}" if expression is not None else
             "the same text does not read as an expression literal")
    # :draft
    return (f"note {key}: claim {claim_name!r}: the domain value "
            f"\"{written}\" is read as written, {_value_in_words(written)}; "
            f"{other}")


def quoting_moved_note(count: int) -> str:
    """Intent:
        The run's note for `count` claims whose record an earlier
        release wrote with its literal quoting.
    """
    many = count != 1
    # :draft
    return (f"note: the stored text of a string literal is corrected in "
            f"{count} claim{'s' if many else ''} recorded by an earlier "
            f"release, which wrote its quotes in a spelling this release "
            f"does not write; {'each is' if many else 'it is'} checked "
            f"again and re-recorded under the corrected text; nothing the "
            f"author wrote changed")


def negation_moved_note(count: int) -> str:
    """Intent:
        The run's note for `count` claims whose record an earlier
        release wrote with a negated relation out of its parentheses.
    """
    many = count != 1
    # :draft
    return (f"note: the stored text of a negated relation is rewritten in "
            f"{count} claim{'s' if many else ''} recorded by an earlier "
            f"release, which wrote a `not` over a relation without "
            f"parentheses of its own; {'each is' if many else 'it is'} "
            f"checked again and re-recorded under the text this release "
            f"writes; nothing the author wrote changed")


def named_moved_note(count: int) -> str:
    """Intent:
        The run's note for `count` claims that name a missing value
        beside an interval or a named type, whose record an earlier
        release wrote in text that did not keep the named value.
    """
    many = count != 1
    # :draft
    return (f"note: {count} claim{'s' if many else ''} recorded by an "
            f"earlier release name{'' if many else 's'} a missing value "
            f"(such as None or nan) that the earlier stored text did not "
            f"keep; {'each is' if many else 'it is'} checked again as "
            f"written and re-recorded under text that keeps the named "
            f"value")


# :draft
def _unrewritten(row: dict) -> dict:
    """Intent:
        A kept record row whose claim mathema could not write this run,
        as a claim the fingerprint hashes verbatim (in no grammar it
        parses), so the record's fingerprint never matches the claims
        as written and the function is checked again on the next run.
    """
    return {"name": row.get("name"), "statement": row.get("statement") or "",
            "grammar": "mathema-unwritten"}


def _unchecked_row(row: dict) -> dict:
    """Intent:
        The report row of a claim whose earlier record row is kept as
        it stands because mathema could not write the claim's stored
        text this run: the row's `claim_row` with verdict `unchecked`
        and stance `undecided`, the verdict the row was recorded with
        as `recorded_verdict`, and a `reason` saying so.
    """
    out = claim_row(row)
    out.pop("counterexample", None)
    out.pop("blocked_by", None)
    # :draft
    out.update({"verdict": "unchecked", "stance": "undecided",
                "recorded_verdict": row.get("verdict"),
                "reason": "mathema could not write this claim's stored "
                          "text, so it was not checked this run; its "
                          "earlier record row is kept as it was"})
    return out


def _record_before(root: str, key: str) -> tuple:
    """Intent:
        `(path, bytes)`: the file the verify sweep writes `key`'s record
        to, and its bytes now, or None for the bytes when there is no
        such file.
    """
    from .spec import record_path, verified_dir
    path = record_path(verified_dir(root), key)
    try:
        with open(path, "rb") as fh:
            return path, fh.read()
    except FileNotFoundError:
        return path, None


def _put_back(before: tuple) -> "str | None":
    """Intent:
        Return a record file to the bytes `_record_before` read, or
        remove it when there was none, so that a read of the store
        later in the same run scope sees what is on disk. None when
        that worked, else the error that stopped it, as `<type>:
        <message>`.
    """
    from . import _run_scope
    from .spec import atomic_write_bytes
    path, data = before
    try:
        if data is None:
            if os.path.exists(path):
                os.remove(path)
            _run_scope.wrote(path)
        else:
            atomic_write_bytes(path, data)
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _key_crash_message(key: str, exc: Exception, doing: str, *,
                       written: bool,
                       restore_error: "str | None" = None) -> str:
    """Intent:
        The problem a sweep reports for a key whose adjudication raised
        `exc` while `doing` (for example "verifying it"): the key, the
        exception's type and message, the innermost frame it was raised
        in, and what became of the key's record. `written` says whether
        this run had already written the key's new record when the
        exception was raised, in which case the sweep put back the
        record the key had before the run (or removed the new one when
        it had none) unless `restore_error` says why it could not;
        otherwise the record on disk (or its absence) is what it was
        before the run.
    """
    import traceback
    frames = traceback.extract_tb(exc.__traceback__)
    # :draft
    where = (f" (raised at {os.path.basename(frames[-1].filename)}:"
             f"{frames[-1].lineno} in {frames[-1].name})" if frames else "")
    # :draft
    record = ("its record was written before the error and could not be "
              f"put back ({restore_error}), so it holds this run's verdicts "
              "and the run that settles them did not finish; delete it and "
              "re-run verify" if written and restore_error else
              "its record was put back as it was before the run" if written else
              "its record was left exactly as it was")
    # :draft
    return (f"{key}: internal error while {doing}: "
            f"{type(exc).__name__}: {exc}{where}; {record}, and the sweep "
            f"went on to the next key. This is most likely a defect in "
            f"mathema, not in the claims")


def _grammar_changes(probes, verified_entry: dict) -> dict:
    """Intent:
        The claims skipped this run as another grammar's that carry a
        real verdict (proven, holds, falsified) recorded under
        mathema's own grammar, `{claim name: the grammar it declares
        now}`.
    """
    recorded = {c.get("name"): c for c in (verified_entry.get("claims")
                                          or []) if isinstance(c, dict)}
    out: dict = {}
    for p in probes:
        grammar = (getattr(p, "meta", None) or {}).get(
            "mathema.foreign_grammar")
        prior = recorded.get(getattr(p, "name", None))
        if grammar is None or prior is None:
            continue
        if prior.get("verdict") in ("proven", "holds", "falsified") and \
                prior.get("grammar") in (None, "mathema") and \
                "mathema.foreign_grammar" not in (prior.get("meta") or {}):
            out[p.name] = grammar
    return out


def _with_grammar_change(row: dict, changes: dict) -> dict:
    """Intent:
        A claim row with `grammar_changed: {from: "mathema", to: ...}`
        when the claim was verified under mathema and now declares
        another grammar.
    """
    moved = changes.get(row.get("claim"))
    if moved is not None:
        row["grammar_changed"] = {"from": "mathema", "to": moved}
    return row


def _with_supersession(row: dict, key: str, pending: dict) -> dict:
    """Intent:
        A claim row with its pending supersession, when the claim was
        re-authored after it was verified: `supersession` holds the
        re-authored text and the command that adopts it, while the
        verified version keeps adjudicating.
    """
    authored = pending.get(row.get("claim"))
    if authored is not None:
        row["supersession"] = {
            "authored": authored,
            "adopt": f"mathema accept {key} {row['claim']} --as superseded"}
    return row
