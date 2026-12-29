# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Whether a function's verified record is current.

`record_freshness` is the test `mathema verify` applies to each key
before it decides whether to check the key again: the record's form
against the live function's, the claims fingerprint, the defaults,
library version, body provenance, language definitions,
pseudo-infinity, definition rows and premise state the record stamped,
whether any stored text could not be read, and then the functions and
module-level constants the function depends on. `read_freshness`
applies the same test to every claimed key under a project root,
reading the source and the stores only: no claim is checked and
nothing is written.

`read_freshness` reads what the sweep in `verify._verify_sweep` reads
before it checks a key: the compendium, the premise rows, the locks,
the verified and declared stores and the unreadable records, the
library population with the library records no claims file applies to
left out, the orphan records a moved function matches, and each key's
claim conflicts and claims (`verify.claims_now`).

A record is one of these states:

- `current`: nothing the record rests on moved.
- `not current`: something moved; `triggers` names what, in the words
  verify writes into a record's `mathema.invalidated_by`.
- `unrecorded`: no record, or one with no recorded form.
- `unresolvable`: the key names no live function.
- `not claimed`: a key `read_freshness` was asked about that is not a
  claimed key under the root.
- `could not import`: the module the key lives in raises on import, or
  a library record's library is not importable here.
- `locked changed`: the function is locked and its form moved.
- `lock out of step`: the record's lock stamp and the lock file
  disagree.
- `unreadable`: the record, or a claim's stored text, cannot be read.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CURRENT = "current"
NOT_CURRENT = "not current"
UNRECORDED = "unrecorded"
UNRESOLVABLE = "unresolvable"
COULD_NOT_IMPORT = "could not import"
LOCKED_CHANGED = "locked changed"
LOCK_OUT_OF_STEP = "lock out of step"
UNREADABLE = "unreadable"
NOT_CLAIMED = "not claimed"

#: the release-move kinds whose record differs from the claims only in
#: how an earlier release spelled the stored text
_SPELLING_MOVES = ("literal-quoting", "not-parentheses", "named-missing-value")


@dataclass(frozen=True)
class FreshnessSignals:
    """Intent:
        What the freshness test read for one key, each condition on its
        own: the lock state, the recorded form, which stamped
        conditions moved, the premise state and definition rows read
        now, the dependencies read now (only when the function's own
        conditions held), and whether one of them changed.
    """
    lock: "str | None" = None
    recorded_form: "str | None" = None
    form_moved: bool = False
    claims_moved: bool = False
    reasoning_moved: bool = False
    premise_now: dict = field(default_factory=dict)
    premises_moved: bool = False
    defaults_moved: bool = False
    definitions_now: dict = field(default_factory=dict)
    definitions_moved: bool = False
    pseudo_infinity_moved: bool = False
    library_version_moved: "tuple | None" = None
    provenance_moved: "str | None" = None
    language_moved: "str | None" = None
    stored_text_unreadable: bool = False
    own_current: bool = False
    deps_now: "list | None" = None
    dependency_changed: bool = False
    newly_read: bool = False


@dataclass(frozen=True)
class RecordFreshness:
    """Intent:
        One key's freshness: its `state` (one of the module's states),
        verify's `why` for the key (None where verify reports no row for
        it), the `triggers` verify computes for the key before it checks
        it, and a one-line `detail`. `signals` holds the conditions
        read on the way, for the sweep that acts on them.
    """
    key: str
    state: str
    why: "str | None"
    triggers: tuple = ()
    detail: str = ""
    signals: "FreshnessSignals | None" = field(default=None, compare=False,
                                                repr=False)


def _conflict_flags(conflicts: list) -> tuple:
    """Intent:
        From one function's claim conflicts (`sync.claim_conflicts`):
        whether a claim's stored text could not be read, whether a
        claim's record differs from it only in an earlier release's
        spelling, and whether a verified claim was re-authored.
    """
    unreadable = spelled_earlier = superseded = False
    for conflict in conflicts or []:
        kind = conflict.get("kind")
        if kind == "unreadable-record":
            unreadable = True
        elif kind == "release-move":
            moves = conflict.get("moved") or ()
            if not moves or any(m in moves for m in _SPELLING_MOVES):
                spelled_earlier = True
        elif kind == "supersession":
            superseded = True
    return unreadable, spelled_earlier, superseded


def record_freshness(key: str, fn, facts, verified_entry: dict, now: dict,
                     conflicts: list, *, verified: dict, locks: dict,
                     premises: dict, root: str, library: bool = False,
                     forced: bool = False,
                     targeted: bool = False) -> RecordFreshness:
    """Intent:
        The freshness of the verified record `verified_entry` of the
        function `fn` at `key`, whose analysed facts are `facts`. `now`
        is the claim set the sweep adjudicates for it
        (`verify.claims_now`: `entry`, `claims`, `fingerprint`) and
        `conflicts` the claim conflicts it was built with. `verified` is
        the verified store a callee's own record is read from, `locks`
        the lock file's entries, `premises` the premise rows in force,
        `library` whether `key` is a library key. `forced` (every key
        is checked) and `targeted` (the keys were named) change only
        the `why` of a current record.

    Notes:
        A claim's identity is read from the record's stored text
        (`spec.recorded_claims_fingerprint`) each time, never from a
        form or fingerprint kept between calls.
        The lock is read first: a lock whose form moved, or one out of
        step with the record, ends the test there.
    """
    from .compendium import premise_state
    from .definitions import definition_state
    from .identity import same_form
    from .inventory import chain_moved, function_dependencies
    from .koine.facts import provenance_change
    from .locks import lock_state
    from .spec import (_dependency_state, recorded_claims,
                       recorded_claims_fingerprint)
    from .transitions import REVERIFY_CAUSE, predates_form_scheme
    from .verify import (_defaults_moved, _dependency_keys, _fired_triggers,
                         _language_definition_moved, _library_version_moved,
                         _only_newly_read, _provenance_moved,
                         _pseudo_infinity_moved)

    lock = lock_state(key, facts.form, locks, verified_entry)
    if lock == "changed":
        return RecordFreshness(
            key, LOCKED_CHANGED, "locked-changed",
            detail=f"locked at form {(locks.get(key) or {}).get('form')}, "
                   f"the code is now {facts.form}",
            signals=FreshnessSignals(lock=lock))
    if lock in ("removed-outside", "moved-outside"):
        return RecordFreshness(
            key, LOCK_OUT_OF_STEP, "lock-" + lock,
            detail=("the record carries a lock stamp the lock file does "
                    "not hold" if lock == "removed-outside" else
                    "the lock file pins another form than the record's "
                    "lock stamp"),
            signals=FreshnessSignals(lock=lock))

    identity = verified_entry.get("identity") or {}
    recorded_form = identity.get("form")
    recorded_fp = identity.get("claims_fingerprint")
    merged_entry = now["entry"]
    current_claims = now["claims"]
    current_fp = now["fingerprint"]
    unreadable, spelled_earlier, superseded = _conflict_flags(conflicts)

    premise_now = premise_state(current_claims, premises)
    recorded_premises = (verified_entry.get("meta") or {}).get(
        "mathema.premise_state")
    defaults_moved = _defaults_moved(fn, merged_entry, verified_entry)
    try:
        definitions_now = definition_state(fn, facts, root)
    except TimeoutError:
        raise
    except Exception:
        definitions_now = {}
    definitions_moved = definitions_now != ((verified_entry.get("meta")
                                             or {}).get(
        "mathema.definition_rows") or {})
    pinf_moved = _pseudo_infinity_moved(fn, facts, merged_entry,
                                        verified_entry)
    version_moved = (_library_version_moved(merged_entry, verified_entry)
                     if library else None)
    body_moved = _provenance_moved(facts, verified_entry)
    language_moved = _language_definition_moved(fn, merged_entry,
                                                 verified_entry)
    recorded_now = recorded_claims_fingerprint(verified_entry, fn)
    # the record holds the claims as written, made under an earlier
    # reasoning version, or differs from them only in a spelling an
    # earlier release wrote: only the reasoning version moved
    same_names = ({c.get("name") for c in recorded_claims(verified_entry)}
                  == {c.get("name") for c in current_claims})
    reasoning_moved = recorded_fp != current_fp and (
        recorded_now == current_fp
        or (spelled_earlier and same_names and not superseded))
    premises_moved = (premise_now != (recorded_premises or {})
                      if premise_now or recorded_premises else False)
    form_same = same_form(facts.form, recorded_form)
    own_current = (bool(recorded_form) and form_same
                   and recorded_fp == current_fp and not defaults_moved
                   and version_moved is None and body_moved is None
                   and language_moved is None
                   and not pinf_moved and not definitions_moved
                   and not unreadable
                   and not premises_moved)

    deps_now = function_dependencies(fn, facts) if own_current else None
    stored = verified_entry.get("dependencies") or []
    dependency_changed = own_current and any(
        _dependency_state(d, verified) == "invalidated"
        for d in deps_now or [])
    if own_current and not dependency_changed:
        # a callee's form stored when this record was adjudicated
        # against the callee's live form: a change re-adjudicates
        # whether or not the callee has a record of its own
        stored_forms = {d.get("key"): d.get("form") for d in stored
                        if d.get("kind") == "function"
                        and d.get("key") and d.get("form")}
        dependency_changed = any(
            d.get("key") in stored_forms and d.get("form")
            and not same_form(d.get("form"), stored_forms[d.get("key")])
            for d in deps_now or [] if d.get("kind") == "function")
    if own_current and not dependency_changed:
        dependency_changed = bool(chain_moved(stored, deps_now or [],
                                              first_listed_moves=False))
    if own_current and not dependency_changed:
        # a callee's body provenance stored when this record was
        # adjudicated against the callee's live one: a body that moved
        # under the same form re-adjudicates too
        stored_bodies = {d.get("key"): d.get("provenance") for d in stored
                         if d.get("kind") == "function" and d.get("key")}
        dependency_changed = any(
            d.get("key") in stored_bodies
            and provenance_change(d.get("provenance"),
                                  stored_bodies[d.get("key")]) is not None
            for d in deps_now or [] if d.get("kind") == "function")
    newly_read = False
    if own_current and not dependency_changed \
            and _dependency_keys(verified_entry.get("dependencies")) \
            != _dependency_keys(deps_now):
        # a dependency dropped or replaced (a callee swapped behind the
        # same name) is a change; dependencies this release reads for
        # the first time, with nothing dropped, are not
        newly_read = _only_newly_read(verified_entry, fn, facts)
        dependency_changed = not newly_read
    if own_current and not dependency_changed:
        # a module-level constant is compared by value against this
        # record's own stored dependency entry, since the form hash
        # does not read a global
        stored_consts = {d.get("name"): d for d in stored
                         if d.get("kind") == "constant"}
        live_consts = {d["name"]: d for d in deps_now or []
                       if d.get("kind") == "constant"}
        dependency_changed = (set(stored_consts) != set(live_consts)
                              or any(stored_consts[n].get("value")
                                     != live_consts[n].get("value")
                                     for n in stored_consts))

    signals = FreshnessSignals(
        lock=lock, recorded_form=recorded_form, form_moved=not form_same,
        claims_moved=recorded_fp != current_fp,
        reasoning_moved=reasoning_moved, premise_now=premise_now,
        premises_moved=premises_moved, defaults_moved=defaults_moved,
        definitions_now=definitions_now,
        definitions_moved=definitions_moved,
        pseudo_infinity_moved=pinf_moved,
        library_version_moved=version_moved, provenance_moved=body_moved,
        language_moved=language_moved, stored_text_unreadable=unreadable,
        own_current=own_current, deps_now=deps_now,
        dependency_changed=dependency_changed, newly_read=newly_read)

    current = own_current and not dependency_changed
    if current and not forced and not targeted:
        return RecordFreshness(key, CURRENT, "fresh", (), "fresh", signals)

    same_claims = form_same and recorded_fp == current_fp
    # :draft
    why = (REVERIFY_CAUSE if recorded_form
           and predates_form_scheme(verified_entry or {})
           else "dependency changed" if dependency_changed
           else (f"library version changed ({version_moved[0]} to "
                 f"{version_moved[1]})") if version_moved is not None
           and recorded_form
           else "defaults changed" if defaults_moved and same_claims
           else "pseudo-infinity changed" if pinf_moved and same_claims
           else "definition rows changed" if definitions_moved
           and same_claims
           else f"{body_moved} changed" if body_moved and same_claims
           else language_moved if language_moved and same_claims
           else "forced (--all)" if forced and own_current
           else "targeted re-verify" if targeted and own_current
           else "no baseline record" if not recorded_form
           else "stored text unreadable" if unreadable and same_claims
           else "mathema's claim rules changed" if reasoning_moved
           and form_same
           else "claims changed" if form_same
           else "form changed")

    if not recorded_form:
        triggers: list = []
    elif predates_form_scheme(verified_entry or {}):
        triggers = ["record-format"]
    else:
        triggers = _fired_triggers(
            form=not form_same,
            claims=recorded_fp != current_fp and not reasoning_moved,
            defaults=defaults_moved,
            pseudo_infinity=pinf_moved, definitions=definitions_moved,
            provenance=body_moved, library_version=version_moved,
            premises=premises_moved,
            dependency=dependency_changed,
            language_definition=language_moved)
        if reasoning_moved:
            triggers.append("reasoning-version")
    state = (CURRENT if current else UNRECORDED if not recorded_form
             else NOT_CURRENT)
    return RecordFreshness(key, state, why, tuple(triggers), why, signals)


def read_freshness(root: str = ".",
                   keys: "list | None" = None) -> "dict[str, RecordFreshness]":
    """Intent:
        The freshness of each claimed key under the project `root` (or
        of `keys` among them), keyed by key, as `mathema verify` would
        find it before checking anything: the source, the claims files
        and the stores are read; no claim is checked and nothing is
        written.

    Notes:
        A callee's record is read as it stands, as verify reads it at
        the start of its run.
        Every claimed key is read whether or not `keys` names it, since
        a named key can rest on one it does not name; `keys` only
        selects which of them are returned. Every key `keys` names is
        in the answer: one that is not a claimed key (a misspelling, or
        a name a package re-exports a function under) is `not claimed`,
        with no `why`, and its `detail` says whether it names a live
        function. `keys` is a collection of keys; a single `str` or
        `bytes` raises TypeError.
        A key that rests on a key verify checks and writes in the same
        run (one not current or unrecorded) is not current: through a
        premise its claims name (trigger `premises`, why "claims
        changed"), or through a definition row of a library function
        its body reaches (trigger `definition-rows`, why "definition
        rows changed"). Verify reads both again after that write, and
        checks the key again when the verdict moved. This applies again
        to each key it marks, until none is left.
        The reader has no forced or targeted run: it reads each key's
        own state, so a key verify checks again only because `all` or
        `only` asked for it reads current here.
        A `triggers` list holds what verify computes before it checks
        the key. The record it writes keeps them less `reasoning-version`,
        which names only the cause of that run's moves; verify adds
        `newly-read` after the check, from the dependencies the check
        itself reads.
        The installed compendium and `spec._CANONICAL` are as they were
        when the reader returns.
    """
    import warnings

    if isinstance(keys, (str, bytes)):
        raise TypeError(f"keys is a collection of keys, not a single "
                        f"{type(keys).__name__}: {keys!r}")
    from . import compendium as _compendium
    from ._run_scope import run_scope
    from .analysis import StateDependenceWarning
    from .spec import _CANONICAL
    installed = _compendium._INSTALLED["root"]
    canonical = dict(_CANONICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", StateDependenceWarning)
            with run_scope():
                return _read_freshness(root, keys)
    finally:
        _CANONICAL.clear()
        _CANONICAL.update(canonical)
        if _compendium._INSTALLED["root"] != installed:
            _compendium._QUIET["on"] = True
            try:
                if installed is None:
                    _compendium.uninstall()
                else:
                    _compendium.install(None if installed == _compendium.BUNDLED
                                        else installed)
            finally:
                _compendium._QUIET["on"] = False


def _read_freshness(root: str, keys: "list | None") -> dict:
    """Intent:
        `read_freshness`, inside its run scope.
    """
    import copy

    from . import analyze
    from . import compendium as _compendium
    from .compendium import _referenced_names, external_premises, is_library_record
    from .compendium import install as _install_compendium
    from .compendium import load_library_claims
    from .conjecture import CanonicalTextError, InvalidConjecture, _resolve_func_ref
    from .locks import load_locks
    from .moved import find_moved
    from .spec import _CANONICAL, load_declared, load_verified, unreadable_verified
    from .sync import claim_conflicts
    from .verify import (_defines_only, _import_failure, _library_population,
                         claims_now)

    _compendium._QUIET["on"] = True
    try:
        _install_compendium(root)
    finally:
        _compendium._QUIET["on"] = False
    library_claims = load_library_claims(root)
    premises = external_premises(root, library_claims=library_claims)
    locks = load_locks(root)
    verified = load_verified(root)
    declared = {key: info for key, info in load_declared(root).items()
                if not _defines_only((info or {}).get("entry"))}
    broken = unreadable_verified(root)
    library = _library_population(root, verified, declared, library_claims,
                                  set())
    for lkey in declared:
        info = library_claims.get(lkey)
        if info is not None and not info.get("bundled"):
            library.setdefault(lkey, info["source"])
    for lkey in library:
        if lkey not in declared:
            info = library_claims[lkey]
            declared[lkey] = {"entry": copy.deepcopy(info["entry"]),
                              "source": info["source"]}
    for key in sorted(set(verified) - set(declared) - set(broken)):
        entry = (verified[key] or {}).get("entry") or {}
        if key in library_claims or not is_library_record(entry):
            continue
        verified = {k: v for k, v in verified.items() if k != key}
    population = sorted(set(verified) | set(declared) | set(broken))
    _CANONICAL.clear()
    moved = find_moved(root, {k: v for k, v in verified.items()
                              if k not in broken}, declared,
                       lambda k: _resolve_func_ref(k, root=root))
    moved_here: dict = {}
    for old_key, new_keys in moved.items():
        for new_key in new_keys:
            moved_here.setdefault(new_key, []).append(old_key)

    out: dict = {}
    rests_on: dict = {}
    for key in population:
        if key in broken:
            out[key] = RecordFreshness(
                key, UNREADABLE, "unreadable-record",
                detail=f"the verified record {broken[key]['source']} "
                       f"{broken[key]['reason']}")
            continue
        verified_info = verified.get(key)
        verified_entry = verified_info["entry"] if verified_info else {}
        declared_info = declared.get(key)
        fn = _resolve_func_ref(key, root=root)
        if fn is None:
            if is_library_record(verified_entry):
                out[key] = RecordFreshness(
                    key, COULD_NOT_IMPORT, None,
                    detail="library claims only, the library is not "
                           "importable here")
                continue
            failure = _import_failure(key, root)
            out[key] = RecordFreshness(
                key, COULD_NOT_IMPORT if failure else UNRESOLVABLE,
                "unresolvable",
                detail=failure or "cannot resolve to a live function")
            continue
        if key in moved_here and not verified_entry:
            out[key] = RecordFreshness(
                key, UNRECORDED, "moved-pending",
                detail=f"no record yet, and its form hash matches the "
                       f"orphan record {', '.join(moved_here[key])}")
            continue
        file_entry = declared_info["entry"] if declared_info else {}
        try:
            conflicts = claim_conflicts(fn, file_entry, verified_entry or None)
            now = claims_now(key, fn, file_entry, verified_entry, conflicts,
                             (declared_info or {}).get("source"))
        except CanonicalTextError as e:
            out[key] = RecordFreshness(key, UNREADABLE, "canonical-text-defect",
                                       detail=str(e))
            continue
        except InvalidConjecture as e:
            out[key] = RecordFreshness(key, UNREADABLE, "unreadable-record",
                                       detail=str(e))
            continue
        out[key] = record_freshness(
            key, fn, analyze(fn), verified_entry, now, conflicts,
            verified=verified, locks=locks, premises=premises, root=root,
            library=key in library)
        signals = out[key].signals
        rests_on[key] = {
            "premises": _premise_keys(_referenced_names(now["claims"]),
                                      premises),
            "definition-rows": set((signals.definitions_now if signals
                                    else None) or {})}
    found = _with_prerequisites_written_first(out, rests_on)
    if keys is None:
        return found
    return {k: found.get(k) or _not_claimed(k, _names_live_function(k, root))
            for k in dict.fromkeys(keys)}


def _names_live_function(key: str, root: str) -> bool:
    """Intent:
        Whether `key` resolves to a live function under `root`; a key
        whose module raises on import does not.
    """
    from .conjecture import _resolve_func_ref
    try:
        return _resolve_func_ref(key, root=root) is not None
    except Exception:
        return False


def _not_claimed(key: str, live: bool) -> RecordFreshness:
    """Intent:
        The answer for `key`, which is not a claimed key: not claimed,
        with a detail saying whether it names a live function (`live`).
    """
    # :draft
    detail = ("not a claimed key; it names a live function, which is "
              "claimed under another key or not at all" if live
              else "not a claimed key, and it names no live function")
    return RecordFreshness(key, NOT_CLAIMED, None, detail=detail)


def _premise_keys(names, premises: dict) -> set:
    """Intent:
        The keys the premise references `names` can resolve to: the key
        a dotted reference names (`pkg.mod.g` for `pkg.mod.g.nonneg`),
        and the key, or each of the ambiguous keys, the premise rows in
        force (`premises`) resolve the reference to.
    """
    keys: set = set()
    for name in names:
        head = name.rpartition(".")[0]
        if head:
            keys.add(head)
        info = premises.get(name)
        if isinstance(info, dict):
            if info.get("key"):
                keys.add(info["key"])
            keys.update(info.get("ambiguous") or [])
    return keys


def _with_prerequisites_written_first(found: dict, rests_on: dict) -> dict:
    """Intent:
        `found` with each current key that rests on a key verify writes
        (one not current or unrecorded, or one this marks) read as not
        current, until no current key rests on a written one. `rests_on`
        holds, per key, the keys its claims' premises name (`premises`)
        and the library keys its definition rows come from
        (`definition-rows`). A key marked carries those triggers, in
        the order verify writes them, and the `why` verify gives: a
        definition row moved, or else its claims changed.
    """
    out = dict(found)
    written = {k for k, r in out.items() if r.state in (NOT_CURRENT,
                                                       UNRECORDED)}
    marked = True
    while marked:
        marked = False
        for key in sorted(out):
            record = out[key]
            if record.state != CURRENT:
                continue
            moved = {trigger: sorted((keys & written) - {key})
                     for trigger, keys in (rests_on.get(key) or {}).items()}
            fired = [t for t in ("definition-rows", "premises")
                     if moved.get(t)]
            if not fired:
                continue
            what = {"definition-rows": "definition rows",
                    "premises": "a premise"}
            detail = "; ".join(
                f"rests on {what[t]} of {', '.join(moved[t])}" for t in fired)
            out[key] = RecordFreshness(
                key, NOT_CURRENT,
                "definition rows changed" if "definition-rows" in fired
                else "claims changed",
                tuple(fired),
                f"{detail}, which verify checks and writes first; verify "
                f"checks this key again when that verdict moves",
                record.signals)
            written.add(key)
            marked = True
    return out
