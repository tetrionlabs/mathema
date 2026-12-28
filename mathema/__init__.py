# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""mathema: Claim-Driven Development, turning software intent into
verifiable evidence.

    import mathema
    r = mathema.check(my_function, claims=["f(-x) == -f(x)"])
    print(r)
    mathema.write_spec(my_function, claims=[...])   # also writes the record

State a claim, verify it against the real function, keep the record. Every
claim is adjudicated on one of two evidence routes: **derive** lifts the
function's body to a sympy expression and decides the claim algebraically
(`proven` is exact, not sampled, see `symbolic.py`), or **probe** calls the
real function on sampled/seeded inputs and checks the claim numerically
(`holds (n=...)`/`falsified`, see `probing.py`). A function that can't be
lifted (a loop, a non-scalar parameter, ...) still gets probe-route
coverage; derive is strictly stronger evidence where it applies, not a
replacement for probe. Every claim binds to the function's identity hashes
so a later change is caught, not silently inherited.

A bare string claim (as above) takes the `best` route: a symbolic proof
is attempted first, and a claim the proof cannot decide falls through to
probing, so the returned entry's `route` names the mechanism that settled
it. To pin the route, build the claim with `route="derive"` or
`route="probe"` and pass it in the same `claims=` list; `mathema.check()`
accepts a pre-built claim object exactly as it accepts a string, so
nothing else about the call changes:

    r = mathema.check(my_function,
                      claims=[mathema.claims.claim("f(-x) == -f(x)", route="derive")])

A `proven` verdict routed `derive` means the proof decided it, never
sampling. When the proof cannot decide, the claim still falls through to
probing, and `Probe.meta["mathema.derive_status"]` on the returned entry
("unliftable" vs. "undecided") records why the proof stopped;
see authoring.md's own claim-grammar section for the full grammar
(`d(...)`/`lim(...)`/`integrate(...)`/`Sum(...)`, domain quantifiers,
`raises(...)`) `route="derive"` understands. `mathema.claims` is this same
`claim()`/`check_conjectures()` pair exposed directly, for calling the
derive route standalone without `check()`'s own built-in-law probing:

    results = mathema.claims.check_conjectures(
        my_function, [mathema.claims.claim("f(-x) == -f(x)", route="derive")])

This package implements the Claim-Driven Development spec: see the sibling
`claim-driven-development` repo's `v0.2.0/` for the workflow definition and
the record schema this package reads and writes (`SPEC_VERSION` below
states which version).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .analysis import (Facts, SourceUnavailable, _intent_block_text,
                       _parse_notes, effective_facts)
from .analysis import analyze_source as analyze_source
# aliased on import: the bare name `claims` is already the conjecture-module
# alias below (`mathema.claims.check(...)`, load-bearing in README/tests), so
# the claims()-decorator is exposed as `claims_decorator` at this level,
# still directly importable as `from mathema.authoring import claims`.
from .authoring import (DomainError, MissingValueError, RangeError,
                        claims as claims_decorator,
                        declared_from_function, enforce_dimensions, enforce_domain,
                        enforce_range,
                        enforce_structure,
                        materialize_declared, parse_docstring_claims,
                        reject_missing, resolve_declared, retrieve)
from .claim_families import _register_builtin_claim_families
from .conjecture import Conjecture, check_conjectures, claim
from .probing import quiet_while_probing as _quiet_while_probing
from .diagnostics import critical_points
from .compiled import CompiledForm, compile_form, numeric_check
from .forms import (Form, SubstitutedForm, Substitution, closed_forms,
                    executable_forms, register_substitution,
                    substituted_forms)
from .identity import form_hash
from .grammar import get_unicode_output, set_unicode_output
from .probing import Probe, probe
from .reason_codes import Category, ClaimReasonCode, ReasonCode, issue
from .spec import SPEC_VERSION
from .targets import Target, TargetError, resolve, resolve_function
from .verify import GateReport, VerifyResult, gate, verify_project
from .suggest import suggest_claims
# exposed for direct, notebook-style exploration of what a function
# lifts to; `mathema.lift_symbolic`, not bare `lift`, since `lift` is
# too generic a name to claim at this module's own top level. See
# docs/authoring.md's "Exploring a function symbolically" section.
from .symbolic import lift as lift_symbolic
from .symbolic._dot import _register_dot_family
from .symbolic._fold import _register_fold_family
from .symbolic._sum import _register_sum_family

from . import conjecture as claims
from . import spec as registry

import os
import sys as _sys
for _alias, _mod in (("claims", claims), ("registry", registry)):
    _sys.modules[f"{__name__}.{_alias}"] = _mod

# The built-in claim families register here, explicitly, once per
# process, not as an import side effect of the modules that define
# them. Any `mathema.*` import runs this package __init__ first, so the
# registry is always populated before check_conjectures() or try_prove()
# can look a family up.
_register_builtin_claim_families()
_register_dot_family()
_register_fold_family()
_register_sum_family()

__version__ = "0.6.6.7"
__all__ = ["claim", "check", "write_spec", "retrieve", "analyze",
           "status", "track_claims",
           "tagged", "Record", "claims", "registry", "SPEC_VERSION",
           "__version__", "claims_decorator", "declared_from_function",
           "resolve_declared", "materialize_declared",
           "parse_docstring_claims", "enforce_domain", "MissingValueError", "enforce_dimensions", "enforce_structure", "reject_missing",
           "DomainError", "RangeError", "enforce_range", "docstring_report", "DocstringReport", "lift_symbolic",
           "critical_points", "suggest_claims", "Conjecture",
           "issue", "ReasonCode", "Category", "ClaimReasonCode",
           "get_unicode_output", "set_unicode_output",
           "Form", "SubstitutedForm", "Substitution", "closed_forms",
           "substituted_forms", "register_substitution",
           "resolve", "resolve_function", "Target", "TargetError",
           "gate", "verify_project", "GateReport", "VerifyResult",
           "executable_forms", "CompiledForm", "compile_form",
           "numeric_check", "form_hash"]


def _pad(text: str) -> str:
    """`text` with each line after its first indented to sit under a
    record line's detail column."""
    return text.replace("\n", "\n           ")


_VOLUNTEERED = ("suggested", "builtin")


def _ranked_lines(probes: list, lines: list, starts: list) -> list:
    """Intent:
        The printed record with the function's stated claims first and
        every row mathema volunteered (`records.row_source` `suggested`
        or `builtin`, a missing-value policy row or a gate excepted)
        folded into one line counting their verdicts, the verdict of a
        claim with a falsified computation line counted as falsified.
        `lines` is the record as printed in order, `starts` each probe
        with the index of its first line there. The lines unchanged when
        no stated claim or no volunteered row is among them.
    """
    from .records import row_source
    from .verify import summary_counts
    import warnings
    ends = [i for _p, i in starts[1:]] + [len(lines)]
    head = lines[:starts[0][1]] if starts else lines
    stated, other, volunteered = [], [], []
    broken = {(p.meta or {}).get("mathema.companion_of") for p in probes
              if (p.meta or {}).get("mathema.companion_of")
              and (p.verdict or "").startswith("falsified")}
    for (p, start), end in zip(starts, ends):
        meta = p.meta or {}
        if meta.get("mathema.companion_of") and start == end:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            source = row_source(meta, p.note or "")
        unit = (p, lines[start:end])
        if meta.get("mathema.policy") or meta.get("mathema.gate"):
            other.append(unit)
        elif source in _VOLUNTEERED:
            volunteered.append(unit)
        else:
            stated.append(unit)
    if not stated or not volunteered:
        return lines
    counts: dict = {}
    for p, _shown in volunteered:
        verdict = "falsified" if p.name in broken else \
            (p.verdict or "unknown").split(":", 1)[0]
        counts[verdict] = counts.get(verdict, 0) + 1
        if p.verdict == "skipped:misspecified":
            counts["misspecified"] = counts.get("misspecified", 0) + 1
    n = len(volunteered)
    count = (f"  {n} built-in check{'s' if n != 1 else ''}: "
             f"{summary_counts(counts)} (record.render(families=True) "
             f"prints them)")
    return [*head, *(ln for _p, shown in stated + other for ln in shown), count]


@dataclass
class Record:
    """The result of checking a function's claims: the facts read off it,
    and one Probe per claim adjudicated (built-in laws plus any claims
    passed in). See the claim-driven-development repo's
    v0.2.0/record-schema.md for the YAML shape this turns into via
    to_spec()/save_spec()."""
    facts: Facts
    probes: list[Probe]
    spec_path: str | None = None
    # `lifted` holds the derive route's own symbolic-lift result
    # (symbolic.Lifted) when the body lifts to a closed form, None
    # otherwise; every reader treats None as a valid value. `concepts`
    # is reserved for a future understanding/Mathemata layer and is
    # always empty.
    lifted: object | None = field(default=None, repr=False)
    concepts: list = field(default_factory=list, repr=False)
    dependencies: list = field(default_factory=list, repr=False)
    # one-deep callee records (inventory.function_dependencies): every
    # sibling function/class/module this function references, with key,
    # file, line, and (for functions) the form hash freshness checks
    # compare against, written into the verified spec as its own
    # section, annotated with per-dependency freshness at record time.
    # namespaced extension data, the same role Probe.meta already plays
    # for one claim; this is the function-level counterpart, for data
    # that isn't a stable, always-computed field (diagnostics.
    # diagnostic_report(), opted into per function, is one user:
    # "mathema.diagnostic_report" -> its own dict). check() fills
    # "mathema.effects" (what examining the source finds the function
    # does, stated under it) and "mathema.not_run" (a check of its own
    # battery mathema could not make: the call, the reason, the gap);
    # anything else a caller sets explicitly
    # when it wants the extra work done.
    meta: dict = field(default_factory=dict, repr=False)
    # the dotted key the function's claims are filed under, which the
    # printed record's commands name; the function's name when unset
    key: str | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return self.render()

    def render(self, families: bool = False) -> str:
        """Intent:
            The record as it prints. Where the function states claims of
            its own (a docstring `Claims:` block, a decorator, `declared=`,
            `claims=`), those come first and the rows mathema volunteered
            (the built-in families a bare `check(fn)` runs, row source
            `suggested` or `builtin`) fold under one count line;
            `families=True` prints every row in the order adjudicated,
            the folded rows included. A record with no stated claim
            prints every row.
        """
        from .analysis import tier_word
        from ._layout import blocks
        from ._missing_words import count_words as _count_words
        lines = [f"mathema.Record({self.facts.name}) · "
                 f"{tier_word(self.facts.tier, self.probes, (self.meta or {}).get('mathema.effects'))} "
                f"· form {self.facts.form}"]
        effects = (self.meta or {}).get("mathema.effects")
        if effects and effects.get("line") \
                and effects["line"] != "no side effects":
            # the header already says a function has no side effects;
            # anything more is stated under it
            lines.append(f"  effects: {effects['line']}")
        not_read = (self.meta or {}).get("mathema.compendium_not_read")
        if not_read:
            lines.append(f"  note: {not_read}")
        # a claim with lines under it prints as a block (see _layout)
        grouped = blocks(self.probes, list(self.facts.params),
                         dict(self.facts.param_kinds), self.key or self.facts.name,
                         _count_words)
        starts: list = []
        for p in self.probes:
            starts.append((p, len(lines)))
            if id(p) in grouped:
                lines.extend(grouped[id(p)])
                continue
            if id(p) in grouped["used"]:
                continue
            mark = {"holds": "holds    ", "falsified": "falsified", "proven": "proven   ",
                    "skipped": "unknown  ", "unknown": "unknown  ",
                    "invalidated": "invalidated"}.get(p.verdict.split(":", 1)[0], p.verdict)
            if p.verdict == "skipped:misspecified":
                mark = "misspecified"
            missing = (p.meta or {}).get("mathema.missing") or {}
            pol = (p.meta or {}).get("mathema.policy")
            if pol:
                # a policy row: its name and claim, where it came from, and
                # the next step when it does not hold; a row with no single
                # behaviour to state reads as a sentence
                if pol.get("sentence"):
                    line = f"  {mark} {p.name}: {pol['sentence']}"
                elif p.verdict.startswith(("unknown", "skipped")):
                    line = f"  {mark} {p.name}: {p.statement}"
                    if pol.get("reason") or p.note:
                        line += "\n           " + _pad(str(pol.get('reason') or p.note))
                else:
                    line = f"  {mark} {p.name}: {p.statement}"
                    if pol.get("reason"):
                        line += f"   [{pol['reason']}]"
                for extra in (pol.get("said"), pol.get("next")):
                    if extra and p.verdict not in ("holds", "proven"):
                        line += "\n           " + _pad(str(extra))
                lines.append(line)
                continue
            gate = (p.meta or {}).get("mathema.gate")
            if gate and p.sketch:
                # a gate names what each parameter's members do and whose
                # word it is; a falsified one its witness and next step
                line = f"  {mark} {p.name}: {p.statement}"
                line += "\n           " + _pad(str(p.sketch))
                if p.counterexample:
                    line += f"\n           counterexample {_pad(str(p.counterexample))}"
                if gate.get("next") and p.verdict not in ("holds", "proven"):
                    line += "\n           " + _pad(str(gate['next']))
                lines.append(line)
                continue
            if p.verdict == "proven":
                # a proof has no trial count the way a probe does: the
                # quantifier (who it holds for) stands in place of
                # "(n=...)", on its own line since it's often longer than
                # the statement it qualifies, with what a missing value
                # of each parameter means
                line = f"  {mark} {p.name}: {p.statement}"
                if (p.route or "").endswith(":within_float64"):
                    # every point run in float64: the count and the
                    # largest delta beside the statement
                    from .records import within_float64_words
                    said = within_float64_words(p.meta)
                    if said:
                        line += f"  ({said})"
                detail = "; ".join(t for t in (p.condition, missing.get("means")) if t)
                if detail:
                    line += f"\n           {detail}"
                # a definition the proof rests on whose comparison did
                # not agree on every value
                for assumed in ((p.meta or {}).get("mathema.assumptions") or {}).get(
                        "definitions") or ():
                    from .domain_relations import agreed_on_every_value, assumption_status
                    if isinstance(assumed, dict) and assumption_status(assumed) == "assumed" \
                            and not agreed_on_every_value(assumed):
                        line += (f"\n           assuming {assumed.get('statement')} "  # :draft
                                 f"({assumption_status(assumed)})")
            else:
                shown = p.statement
                if (p.condition or "").startswith("let |inf| be ") \
                        and "|inf|" not in (shown or ""):
                    # the pseudo-infinity that bounded the computation
                    shown = f"{p.condition.split(', ', 1)[0]}, {shown}"
                line = f"  {mark} {p.name}: {shown}"
                if p.verdict == "falsified" and (p.meta or {}).get(
                        "mathema.not_reproduced"):
                    # a float64 witness no child process could re-run
                    line += "  (uncorroborated)"  # :draft
                if p.verdict == "holds" and (p.route or "").endswith(":within_float64"):
                    from .records import within_float64_words
                    said = within_float64_words(p.meta)
                    if said:
                        line += f"  ({said})"
                stated = ((p.meta or {}).get("mathema.assumptions") or {}).get("definitions")
                if p.verdict == "holds" and stated:
                    # a row resting on stated definitions counts the
                    # comparisons made, and names each that skipped
                    from .domain_relations import (agreed_on_every_value,
                                                   assumption_entry_text)
                    line += f" ({p.n} comparisons)"  # :draft
                    detail = "; ".join(t for t in (p.condition, missing.get("means")) if t)
                    if detail:
                        line += f"\n           {detail}"
                    for assumed in stated:
                        if isinstance(assumed, dict) and assumed.get("status") == "assumed" \
                                and not agreed_on_every_value(assumed):
                            line += (f"\n           assuming "  # :draft
                                     f"{assumption_entry_text(assumed)}")
                elif p.verdict == "holds" and p.n:
                    from ._missing_words import count_words
                    line += f" ({count_words(p.n, (p.meta or {}).get('mathema.drawn'))})"
            if p.verdict != "proven" and p.note and (
                    p.verdict.split(":", 1)[0] in ("unknown", "skipped")
                    or missing.get("said") or missing.get("returned")):
                # what happened at a missing input, or why the row is
                # open, said once under the row
                line += "\n           " + _pad(str(p.note))
            elif p.verdict == "proven" and (missing.get("said") or missing.get("returned")) \
                    and p.note:
                line += "\n           " + _pad(str(p.note))
            if p.counterexample:
                line += f"\n           counterexample {_pad(str(p.counterexample))}"
            if (p.meta or {}).get("mathema.correction"):
                line += "\n           " + _pad(str(p.meta["mathema.correction"]))
            for said in (p.meta or {}).get("mathema.let_warning") or ():
                line += f"\n           warning: {said}"
            stratum = getattr(p, "stratum", None)
            if stratum:
                # which stratum the falsification indicts, one line:
                # the verdict above is unchanged, this only classifies
                parts = []
                if stratum.get("mathematics"):
                    parts.append(f"mathematics {stratum['mathematics']}")
                if stratum.get("cause"):
                    parts.append(stratum["cause"])
                elif stratum.get("blame"):
                    parts.append(f"blame {stratum['blame']}")
                if parts:
                    line += f"\n           [{', '.join(parts)}]"
            lines.append(line)
        if not families:
            lines = _ranked_lines(self.probes, lines, starts)
        return "\n".join(lines)

    def to_spec(self) -> dict:
        from .spec import to_spec
        return to_spec(self)

    def save_spec(self, path: str) -> str:
        """Write the decoupled spec: intent, identity, claims, references,
        and the reasoning chain, as standalone YAML bound to the identity
        hashes."""
        from .spec import save_spec
        return save_spec(self, path)


def analyze(fn) -> Facts:
    """Machine-derived facts about a function: parameters, purity, guards,
    structural shape. Pure `ast`, no probing, no claim verification.

    Falls back to a documentation-only record (tier 0) for callables with no
    retrievable Python source (builtins, C extensions): the docstring states
    the intent, and probing still runs against the live callable."""
    injected = getattr(fn, "__mathema_facts__", None)
    if isinstance(injected, Facts):
        # a resolver-built proxy carries the facts its frontend could
        # honestly state (a namespaced form hash, real param kinds,
        # tree=None); they are richer than the doc-only fallback the
        # source-less path below would produce, so they win outright
        return effective_facts(fn)
    try:
        facts = effective_facts(fn)
    except SourceUnavailable:
        return _doc_only_facts(fn)
    facts.tier = 3 if not facts.is_pure else 2
    return facts


def _doc_only_facts(fn) -> Facts:
    """A documentation-only record (tier 0) for callables without Python
    source. Intent is the author's documented claim: a real but weak
    evidence class, and the only one available for compiled code."""
    import hashlib
    import inspect

    from . import _exits
    from ._signatures import callable_signature
    from .intent import parse_doc

    doc = inspect.getdoc(fn) or ""
    parsed = parse_doc(doc)
    name = getattr(fn, "__name__", "callable")
    try:
        sig = callable_signature(fn)
        params = [n for n, p in sig.parameters.items()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                  and p.default is p.empty]
        sig_str = str(sig)
    except (ValueError, TypeError):
        params, sig_str = [], "(…)"
        for arity in (1, 2, 3):
            try:
                _exits.call(fn, *[0.5] * arity)
            except TypeError:
                continue
            except Exception:
                pass  # domain error still confirms the arity
            params = [f"x{i}" for i in range(arity)] if arity > 1 else ["x"]
            sig_str = "(" + ", ".join(params) + ")"
            break
    from .analysis import finite_annotation_domains, signature_kinds
    try:
        kinds, detected, undrawable = signature_kinds(fn, params)
    except Exception:
        kinds, detected, undrawable = {p: "unknown" for p in params}, {}, {}
    try:
        finite = finite_annotation_domains(fn)
    except Exception:
        finite = {}
    return Facts(
        name=name,
        signature=sig_str,
        params=params,
        # read from the signature, as the sourced analysis reads its
        # annotations: the kind, the runtime type and the finite domain
        # each parameter's type states
        param_kinds=kinds,
        runtime_types=detected,
        undrawable=undrawable,
        finite_domains=finite,
        returns_kind="unknown",
        docstring=doc or None,
        source="<no Python source; documentation-only record>",
        effects=[],
        # purity cannot be established without source: null, per the
        # record schema (and the general rule: a tool never reports a
        # stronger epistemic state than it has a basis for). Probes
        # still check determinism empirically either way.
        is_pure=None,
        loops=[], comprehensions=[], recursion=False, branch_count=0,
        call_groups={"math": [], "builtin": [], "external": []},
        max_loop_depth=0, lines=0,
        form="doc:" + hashlib.sha256((doc or name).encode()).hexdigest()[:8],
        sigh=hashlib.sha256(sig_str.encode()).hexdigest()[:12],
        tier=0, tree=None,
        doc_intent=_intent_block_text(doc) or parsed.summary or None,
        doc_refs=parsed.refs,
        doc_hints=parsed.concept_hints,
        doc_notes=_parse_notes(doc),
    )


def _expand_claim_keywords(claims: list, fn, facts, parent_domain: dict,
                           extensive: bool) -> list:
    """Intent:
        Replace battery keywords inside a claims list with the hazard
        claims they name: `defined` / `excluding` / `stable` /
        `stateless` (and their long/spaced spellings) each expand to
        the RELEVANT members, the same structural gates
        suggest_claims applies decide relevance, so a keyword asks a
        question, never forces an irrelevant claim. Everything else
        (law strings, Conjectures) passes through untouched, and the
        expanded claims carry source "user": a keyword is adoption,
        so its claims gate like any hand-written one.

    Notes:
        A string that is neither a keyword nor parseable as a law,
        but is closely spelled to a keyword, raises with the whole
        keyword vocabulary and its meanings, a near-miss teaches
        the battery rather than failing as a grammar error. Keyword
        claims never carry a route: the safety members are examine
        by construction.
    """
    from dataclasses import replace as _replace

    from .conjecture import InvalidConjecture, claim
    from .families import close_keyword, expand_keyword, keyword_help
    from .suggest import suggest_claims

    out: list = []
    suggested = None
    for item in claims:
        if isinstance(item, dict):
            # the claims-file row shape, accepted at the call site the
            # same way a claims.yaml row is: one shared construction
            # (spec._declared_conjecture), so the two spellings can
            # never parse differently. A row with no `source` of its
            # own is a call-site claim, exactly like a law string here
            from .spec import _declared_conjecture
            row = dict(item)
            row.setdefault("source", "user")
            out.append(_declared_conjecture(row))
            continue
        if not isinstance(item, str):
            out.append(item)
            continue
        member_names = expand_keyword(item)
        if member_names is None:
            try:
                claim(item)
            except InvalidConjecture:
                near = close_keyword(item)
                if near is not None:
                    raise InvalidConjecture(
                        f"unknown claim {item!r}; did you mean the "
                        f"battery keyword {near!r}? keywords: "
                        f"{keyword_help()}") from None
                raise
            out.append(item)
            continue
        if suggested is None:
            suggested = suggest_claims(fn, facts=facts,
                                       extensive=extensive)
        for cj in suggested:
            if cj.name.split("[", 1)[0] in member_names:
                out.append(_replace(cj, source="user"))
        if "excluded_outside_domain" in member_names:
            # never battery-suggested: generated here per parameter
            # the function-level parent domain bounds (there is no
            # outside otherwise); a claim's own quantifier is not a
            # function-level domain and generates nothing here
            for p in sorted(parent_domain):
                if p in facts.params:
                    out.append(claim(f"excluded_outside_domain({p})"))
    return out


def _refuse_name_collisions(entries: list) -> list:
    """Intent:
        The claims a check adjudicates, keyed by name: an exact
        duplicate (same name, statement and domain) is one claim, and
        two distinct claims under one name are refused.

    Raises:
        InvalidConjecture: when two distinct claims take the same name
            (four domain variants of one law all auto-name `f_mi_ge_0`,
            say), since a name keys the claim's pins, locks and
            verified row and cannot stand for two claims.
    """
    import json

    from .conjecture import InvalidConjecture

    def _stmt(c):
        return c.get("statement") or c.get("law")

    def _identity(c):
        # the full identity, statement and domain: a domain lives in its
        # own field, not the (domain-stripped) statement
        return (c.get("name"), _stmt(c),
                json.dumps(c.get("domain") or {}, sort_keys=True,
                           default=str))

    seen: dict = {}
    for c in entries:
        seen.setdefault(_identity(c), c)
    by_name: dict = {}
    for c in seen.values():
        prior = by_name.setdefault(c.get("name"), c)
        if prior is not c:
            raise InvalidConjecture(
                f"two claims take the name {c.get('name')!r} "
                f"({_stmt(prior)!r} and {_stmt(c)!r}); give each an "
                f"explicit name (claim(..., name=...), or `name:` in a "
                f"claims file)")
    return list(seen.values())


def _domains_from_claims(claims) -> dict:
    """Intent:
        The parameter domains declared by the `for` quantifiers of the
        claims being checked, so the built-in battery samples inside the
        region their author actually declared.

    Notes:
        A claim that will not parse is ignored here and reported by the
        ordinary path instead, so this never changes which errors a
        caller sees. Where two claims bound the same parameter, the
        first stands: the battery only needs one legal region to
        synthesise a call in, and each claim is still adjudicated
        against its own domain regardless. A `let` binding of a single
        value is a pin for that claim's calls, not a region, and is left
        out. The built-in battery is the only reader: these regions
        never become a function-level domain for any claim.
    """
    from .conjecture import _single_point, claim as _claim

    out: dict = {}
    for c in claims or ():
        try:
            parsed = _claim(c) if isinstance(c, str) else c
        except Exception:
            continue
        pinned = set(getattr(parsed, "free_vars", None) or ())
        for name, bound in (getattr(parsed, "domain", None) or {}).items():
            if name in pinned and _single_point(bound) is not None:
                # a `let p be 0` pin passes that value to this claim's
                # calls only; it is no region for the battery
                continue
            out.setdefault(name, bound)
    return out


def _offer_splits(fn, facts, claims: list, probes: list,
                  written: list) -> None:
    """Record on each falsified value claim falsified only below some
    length the split that turns it into two held rows
    (`_split.split_offer`), as `mathema.split`, with the claim's text
    as its author wrote it (`written`, the call-site strings), else as
    the record renders it."""
    from ._split import split_offer
    from .conjecture import claim as _parse
    from .spec import canonical_claim_text
    texts = {}
    for c in written:
        try:
            texts[_parse(c).name] = c
        except Exception:
            continue
    by_name = {}
    for c in claims:
        try:
            cj = _parse(c) if isinstance(c, str) else c
            text = texts.get(cj.name) or canonical_claim_text(cj)
        except Exception:
            continue
        by_name[cj.name] = (cj, text)
    for p in probes:
        meta = p.meta or {}
        cj, text = by_name.get(p.name, (None, None))
        if cj is None or meta.get("mathema.companion_of") \
                or meta.get("mathema.policy") or p.verdict != "falsified":
            continue
        try:
            offer = split_offer(fn, facts, cj, p, text)
        except Exception:
            offer = None
        if offer is not None:
            p.meta = {**meta, "mathema.split": offer,
                      "mathema.split_statement": text}


def _matrix_names_of(fn) -> frozenset:
    """The parameters `fn`'s signature declares as matrices, over which
    bars in a claim (`|A|`) read as the determinant."""
    from .types import matrix_param_names
    try:
        return frozenset(matrix_param_names(fn))
    except Exception:
        return frozenset()


#: the environment variable that turns the built-in checks back on
BUILTIN_CHECKS_VARIABLE = "MATHEMA_BUILTIN_CHECKS"


def builtin_checks_on(written: bool = False) -> bool:
    """Intent:
        Whether `check()` runs its built-in checks (the structural
        battery, the shape and type probes, and the rows for a value
        that is not there) on a function, `written` saying whether a
        person wrote a claim for it. Each calls the function with values
        mathema generates, so by default they run only where a written
        claim already has it run; `MATHEMA_BUILTIN_CHECKS` set to `on`
        runs them everywhere and `off` nowhere.
    """
    mode = os.environ.get(BUILTIN_CHECKS_VARIABLE, "").strip().lower()
    if mode == "on":
        return True
    if mode == "off":
        return False
    return written


def _has_written_claim(fn, claims, declared) -> bool:
    """Intent:
        Whether a person wrote a claim for `fn`: one passed at the call
        site, a mathema type marker in its signature, one in its
        retrieved entry (`declared`: a claims file, its docstring, its
        decorator), or, with no entry, one on the function object itself.
    """
    if claims:
        return True
    from .types import has_markers
    if has_markers(fn):
        return True
    from .authoring import declared_from_function
    from .spec import entry_claims
    try:
        entry = declared if declared is not None else {"claims": declared_from_function(fn)}
        return bool(entry_claims(entry))
    except Exception:
        return False


@_quiet_while_probing
def check(fn, claims: list | None = None, domain: dict | None = None,
         trials: int | None = None,
         trials_downscale: float | None = None, extensive: bool = False,
         declared: dict | None = None,
         known_premises: dict | None = None,
         pseudo_infinity=None, runtime_types: dict | None = None,
         trials_scale: float | None = None) -> Record:
    """Verify a function's claims, each adjudicated against the real
    function.

        mathema.check(ema)                                    # + suggested claims
        mathema.check(ema, claims=["f(x, 1.0) == x[-1]"])      # add a claim
        mathema.check(ema, claims=[])                          # declared surfaces only
        mathema.check(ema, domain={"alpha": (0, 1)})
        mathema.check(ema, declared=mathema.retrieve(ema))     # + file claims

    check is IO-free: it reads only what travels with the function
    object (decorator, docstring, type markers) and never touches the
    project's files. What mathema itself ships about libraries (the
    bundled compendium: numpy's sqrt has no value below zero, ...)
    applies to every call, as the engine's own knowledge; a project's
    own compendium files apply once `compendium.install(root)` ran:
    in a project with compendium files of its own, call
    `mathema.compendium.install(root)` first so check() reads the rows
    `mathema verify` reads; otherwise the record's
    `meta["mathema.compendium_not_read"]` says the files were not read. The file-declared layer, the highest-precedence
    authoring surface, therefore reaches it only through `declared=`,
    a retrieved entry from `mathema.retrieve(fn, root)`. Call-site
    `claims=` still wins per claim name over everything retrieved.
    `write_spec()`, the CLI, and the MCP tools do this join for you;
    a bare `check(fn)` adjudicates the function-attached surfaces only.

    `claims` omitted (`None`) defaults to `suggest_claims(fn)`'s
    own proposals, monotonicity/affine-ness/convexity, symmetry,
    idempotence, commutativity/associativity, raises(...) guards, each
    adjudicated at the best evidence level actually available (a proof
    when the function lifts, probing otherwise, see suggest_claims()'s
    own docstring). `claims=[]` (an explicit empty list, not merely
    omitted) means declared surfaces only: no suggested claims are
    added, while the built-in structural probes and the function's own
    decorator/docstring/type-marker claims still run, and so does a
    `declared=` entry when one is passed. Any other explicit `claims=[...]` is
    checked as given, unioned with whatever the function's own decorator
    or docstring declares.

    `domain` declares parameter limits: algebraic probes sample inside
    the declared domain. Whether the code REJECTS out-of-domain input
    is its own declared claim, `excluded_outside_domain(p)`, state it
    explicitly, opt in with the `excluding` keyword, or get it
    auto-declared by @enforce_domain (the decorator that makes it
    true). There is no adjudication mode: a declared exclusion that
    trials find unenforced is falsified with the accepted value as
    witness; an undeclared one reports nothing. See
    claim-driven-development's v0.2.0/claim-anatomy.md, "Domain:
    declared vs enforced".

    `known_premises` is caller-supplied context for `assuming <name>
    holds` references that resolve nowhere in the batch: a mapping of
    claim name to a human line (usually from
    `compendium.external_premises`) that the missing-prerequisite note
    then includes. Data only; it never satisfies a premise, and
    check() itself stays IO-free. An entry `{"cycle": True}` marks a
    reference the caller found in a premise cycle across functions: a
    claim naming it is skipped as a premise cycle.

    `runtime_types` (`{param: "pandas.Series"}`, else a `declared`
    entry's `runtime_types:`) names the runtime type of a parameter
    whose signature names none, for code that cannot be annotated.

    `pseudo_infinity` is the function level of the operational
    infinity: how far each claim's computation (the probe route and
    the `[float]` companion) runs along an unbounded direction, unless
    the claim states its own `let |inf| be`. Omitted, a `declared=`
    entry's `pseudo_infinity:` field applies, else the project's
    `MATHEMA_PSEUDO_INFINITY`, else the number representation's maximum
    (`sys.float_info.max` for float64). A
    proof never reads it. Where the value that applied bounds a
    direction of a claim's domain, the claim's computation rows show it
    as `let |inf| be <value>` (the displayed claim, `condition` and the
    notes) and record its level in `meta["mathema.pseudo_infinity"]`; a
    value
    `let |inf| be` would refuse raises `InvalidDomain`.

    `extensive` reaches every route this call touches: `probe()`'s own
    critical-point sampling hints and `domain_safe[...]` probe, and a
    `route="derive"` claim's case-split fallback. Default `False`
    everywhere; real, opt-in cost when set.

    A parameter or return type hinted with a mathema type marker
    (`Annotated[float, Probability]`, `Annotated[list, Shape("m", "n")]`,
    see types.py) contributes its own claims automatically: a domain
    marker merges into `domain` (an explicitly passed bound for the same
    parameter wins), and a `Shape` marker adds a structural probe. Purely
    additive, a function with no markers behaves exactly as before.

    Domains are per claim. The signature markers and `domain=` together
    are the function-level parent domain; each claim is adjudicated over
    that parent with its own `for` bindings overriding it per parameter,
    and one claim's bindings never reach another claim. A claim's record
    states its own bindings in `domain`/`condition` and whatever the
    parent supplied in `meta["mathema.parent_domain"]`.

    A `@claims_decorator(...)`-tagged function, or a docstring `Claims:`
    block (see authoring.py), also contributes its claims automatically,
    same as the type markers above; `claims=` passed here is unioned
    with those, winning per claim name on a collision (an explicit call-
    site claim is the most deliberate of the three; see
    authoring.declared_from_function's own decorator-over-docstring rule
    for the same reasoning one layer in).

    check never calls a function whose source, as `examine` reads it,
    changes the file system, connects to another computer, starts or
    ends a program, waits, or changes the environment or the working
    folder (`_examine.call_refusal`): a claim that needs a call reads
    `unknown`, its `meta["mathema.not_called"]` naming the effect and
    the site, the record's meta says the same, and a verdict reached
    without a call stands. A function whose effects examine cannot
    read, or that changes state the process keeps between calls, is
    checked in a child process, where that state ends with the child
    (`_child_run`).
    """
    from . import _exits
    from ._examine import call_refusal
    from ._instance_callable import read_through
    read, not_read = read_through(fn)
    record = _exits.gated(
        fn, call_refusal(read if not_read is None else fn),
        lambda: _check(fn, claims, domain, trials, trials_downscale,
                       extensive, declared, known_premises, pseudo_infinity,
                       runtime_types, trials_scale))
    if record.facts is None:
        # a record a child process sent: its facts and symbolic form are
        # read here, from the source, as the check read them
        read_fn, record.facts = _check_facts(fn, declared, runtime_types)
        try:
            record.lifted = lift_symbolic(read_fn, record.facts)
        except Exception:
            record.lifted = None
    return record


def _check_facts(fn, declared, runtime_types) -> tuple:
    """Intent:
        The function `check` reads (`fn`, or the function a callable
        instance runs) and its facts, with the runtime types a
        claims-file entry names.
    """
    from ._instance_callable import read_through
    read, not_read = read_through(fn)
    if not_read is None:
        fn = read
    facts = analyze(fn)
    if runtime_types is None and declared is not None:
        runtime_types = declared.get("runtime_types")
    if runtime_types:
        # a claims-file entry names the runtime types of code its
        # signature cannot state
        from .analysis import with_declared_runtime_types
        facts = with_declared_runtime_types(facts, fn, runtime_types)
    return fn, facts


def _check(fn, claims, domain, trials, trials_downscale, extensive, declared,
           known_premises, pseudo_infinity, runtime_types,
           trials_scale) -> Record:
    """Intent:
        `check`'s adjudication of `fn`, inside the refusal `check`
        holds for it (`_exits.refusing`).
    """
    from . import _exits
    refused = _exits.refusal()
    from .probing import resolve_trials_downscale
    trials_scale = resolve_trials_downscale(trials_downscale, trials_scale)
    from .compendium import ensure_bundled
    from .probing import _RISK, _SPECIALS
    from .spec import declare, entry_claims
    from .types import _TYPE_PROBE_TRIALS, domain_from_signature, type_probes

    ensure_bundled()
    fn, facts = _check_facts(fn, declared, runtime_types)
    if runtime_types is None and declared is not None:
        runtime_types = declared.get("runtime_types")
    # the function-level parent domain: signature markers, then an
    # explicit domain= winning per parameter. Each claim is adjudicated
    # over this parent with its own `for` bindings overriding it per
    # parameter; one claim's bindings never reach another claim.
    parent_domain = {**domain_from_signature(fn), **(domain or {})}
    # the built-in battery only needs somewhere the function can be
    # called: a parameter the parent leaves open is synthesised inside
    # a region some claim declared for it, so the battery never reports
    # a raise outside every region the author stated
    battery_domain = {**_domains_from_claims(claims), **parent_domain}

    from .inventory import function_dependencies
    deps = function_dependencies(fn, facts)

    def _stamp_surface(ps, surface):
        # the authoring-surface provenance output rows fold into their
        # `source` field (records.row_source); claim-route probes carry
        # theirs from the conjecture instead
        for p in ps:
            meta = dict(p.meta or {})
            meta.setdefault("mathema.surface", surface)
            p.meta = meta
        return ps

    builtin = builtin_checks_on(_has_written_claim(fn, claims, declared))
    # a function check does not call runs no battery and leaves no row
    # for it, as for one established impure
    battery = (probe(fn, facts, domain=battery_domain or None,
                     trials=trials, trials_scale=trials_scale, extensive=extensive)
               if builtin and refused is None else [])
    # a battery call mathema could not build is a check not run: it
    # leaves no row, and what it tried and why stays in the record meta
    not_run = [{"check": p.name, "statement": p.statement, "reason": p.note or "",
                "gap": (p.meta or {}).get("mathema.probe_gap")}
               for p in battery if p.name == "callable" and p.verdict == "skipped"]
    probes = _stamp_surface(
        [p for p in battery if not (p.name == "callable" and p.verdict == "skipped")],
        "builtin")

    type_trials = trials or _TYPE_PROBE_TRIALS
    scale = min(1.0, trials_scale)
    if scale < 1.0:
        type_trials = max(_RISK.min_trials_floor_when_scaled, len(_SPECIALS),
                          round(type_trials * scale))
    if builtin and refused is None:
        probes = probes + _stamp_surface(
            type_probes(fn, trials=type_trials, domain=battery_domain or None),
            "types")

    # whether this list is the caller's or mathema's own matters for
    # precedence below: a call-site claim is the MOST deliberate
    # surface, a suggestion the least
    suggested = claims is None
    if suggested:
        claims = suggest_claims(fn, facts=facts, extensive=extensive)
    claims = _expand_claim_keywords(claims, fn, facts, parent_domain,
                                    extensive)
    mats = _matrix_names_of(fn)
    built = [claim(c, matrix_names=mats) if isinstance(c, str) else c
             for c in claims]
    explicit = []
    for cj in built:
        entry = declare(cj)
        # declare()'s serialized form keeps only importable dotted
        # refs; the caller's actual callables ride beside it under an
        # in-memory-only key (never written to any store), re-attached
        # when the merged entry is rebuilt into claims
        live = {k: v for k, v in (getattr(cj, "funcs", None) or {}).items()
                if callable(v)}
        if live:
            entry["__live_funcs__"] = live
        entry["__written__"] = getattr(cj, "written", "") or getattr(cj, "raw", "")
        explicit.append(entry)
    # distinct claims that name alike (four domain variants of one law)
    # cannot share the name-keyed merge below
    explicit = _refuse_name_collisions(explicit)
    from .spec import merge_entries
    # a retrieved entry already carries the function surfaces merged
    # with the file store at the documented precedence; without one,
    # the function's own surfaces stand in (read off the object, so
    # check() stays IO-free)
    authored = (dict(declared) if declared is not None
                else {"claims": declared_from_function(fn)})
    if suggested:
        # a suggestion must never outrank a same-named authored claim.
        # It used to: the suggestion won the merge, so a human's
        # declared claim came back source "suggested", gates false,
        # and its verdict silently stopped counting toward the gate.
        merged_entry = merge_entries({"claims": explicit}, authored,
                                     on_conflict="silent")
    else:
        # a call-site claim overlays, winning per name: documented
        # precedence, the caller is expressing intent now
        merged_entry = merge_entries(authored, {"claims": explicit},
                                     on_conflict="silent")
    all_claims = entry_claims(merged_entry)
    if pseudo_infinity is None and declared is not None:
        pseudo_infinity = declared.get("pseudo_infinity")
    from . import policy as _policy
    with _policy.batch():
        adjudicated: list = []
        if all_claims:
            adjudicated = check_conjectures(fn, all_claims, domain=parent_domain or None,
                                            trials=trials, trials_downscale=trials_scale,
                                            facts=facts, extensive=extensive,
                                            known_premises=known_premises,
                                            float_companions=True,
                                            pseudo_infinity=pseudo_infinity)
            probes = probes + adjudicated
        # what f does with a value that is not there, for every parameter
        # that admits one and no stated policy row covers; a bare check
        # (no claim written, only suggestions) judges only the absence an
        # Optional annotation admits
        written = not suggested or bool(entry_claims(authored))
        covered = {(pol["kind"], pol.get("parameter"), pol.get("member"),
                    pol.get("premise") or "") for pol in
                   ((p.meta or {}).get("mathema.policy") for p in probes)
                   if pol and pol.get("source") == "stated"}
        # a record whose claims all report the mathematics line alone
        # (derive:math_only) carries no policy row: what the computation
        # does with a value that is not there is outside their remit
        from .gates import MATH_ONLY_ROUTE
        mathematics_only = bool(all_claims) and all(
            getattr(c, "route", None) == MATH_ONLY_ROUTE for c in all_claims)
        # a record whose value claims are all misspecified carries none
        # either: the domain they state has no points to draw from
        value_rows = [p for p in adjudicated
                      if not (p.meta or {}).get("mathema.policy")]
        misspecified_only = bool(value_rows) and all(
            p.verdict == "skipped:misspecified" for p in value_rows)
        if builtin and not mathematics_only and not misspecified_only \
                and refused is None:
            probes = probes + _policy.default_rows(
                fn, facts, parent_domain or {}, covered, _policy.row_name,
                optional_only=not written)
        from .conjecture import link_claim_groups
        link_claim_groups(probes)
    if all_claims and refused is None:
        # the split offer's own runs are not the record's claims: they
        # stay out of the calls the policy rows read
        _offer_splits(fn, facts, all_claims, probes,
                      [c for c in (claims or ()) if isinstance(c, str)])
    if not all_claims:
        # a bad function-level or project value refuses even with
        # nothing to adjudicate
        from .records import resolve_pseudo_infinity
        resolve_pseudo_infinity(None, pseudo_infinity)
    from .concepts import Concept, concepts_for, flat_union
    sources = concepts_for(facts, probes)
    dismissed = set(((declared or {}).get("meta") or {}).get(
        "mathema.concepts_dismissed") or [])
    if dismissed:
        # a curated dismissal silences the suggestion, permanently;
        # keyword hints are inferences and never re-offer a tag a
        # person has already said no to
        sources = {k: [c for c in v if c not in dismissed]
                   for k, v in sources.items()}
    # keyword hints are inferences, not assertions: they ride the
    # provenance split, clearly labeled, but never the interop union
    # or the record's own concepts field
    asserted = {k: v for k, v in sources.items()
                if k in ("declared", "mechanism") and v}
    concept_objs = [Concept(name, src)
                    for src, names in asserted.items() for name in names]
    meta: dict = {}
    if asserted or sources.get("keyword"):
        # the spec's own interop shape (a flat list under
        # meta.concepts) plus the un-flattened provenance beside it
        meta = {"mathema.concept_sources": {k: v for k, v in sources.items()
                                            if v}}
        if asserted:
            meta["concepts"] = flat_union(asserted)
    # the derive route's closed form, kept on the record so the math
    # section can state it (a proof's subject, rendered and exact).
    # Guarded: an unliftable body simply leaves the field None, which
    # every reader already treats as a valid value.
    try:
        lifted = lift_symbolic(fn, facts)
    except Exception:
        lifted = None
    from .authoring import _fn_key
    if not_run:
        meta = {**meta, "mathema.not_run": not_run}
    if facts.tree is not None:
        # what examining the source finds the function does beyond
        # returning a value, stated under the function
        from ._examine import effects_line
        effects = effects_line(fn)
        if effects is not None:
            meta = {**meta, "mathema.effects": effects}
    if refused is not None:
        meta = {**meta, "mathema.not_called": refused}
    from .compendium import uninstalled_project_note
    try:
        not_read = uninstalled_project_note(fn)
    except Exception:
        not_read = None
    if not_read:
        meta = {**meta, "mathema.compendium_not_read": not_read}
    from .inventory import RECEIVER_READING
    # the dependencies were read with the calls made through a receiver,
    # a method's own and those of every method along the chain: a record
    # that says so is compared as written
    meta = {**meta, RECEIVER_READING: True}
    return Record(facts=facts, probes=probes, dependencies=deps,
                  concepts=concept_objs, meta=meta, lifted=lifted, key=_fn_key(fn))


def write_spec(fn, claims: list | None = None, root: str = ".",
               key: str | None = None, **kwargs) -> Record:
    """The one-call IO workflow: retrieve the declared layer from the
    project store, check the function's claims against it, write the
    record into the store (.mathema/verified/), and return the Record.

        mathema.write_spec(my_fn, claims=[...])
        mathema.write_spec(my_fn, domain={"a": (0, 1)}, strict=True)

    This is `retrieve` + `check` + `spec.record` composed; `check`
    itself stays IO-free.
    """
    from .authoring import retrieve
    from .spec import declare, merge_entries, record

    declared = retrieve(fn, root)
    from .compendium import external_premises as _external_premises
    from .compendium import install as _install_compendium
    _install_compendium(root)
    kwargs.setdefault("known_premises", _external_premises(root))
    rec = check(fn, claims=claims, declared=declared, **kwargs)
    if key is None:
        from .authoring import _fn_key
        key = _fn_key(fn)
    # The written claims_fingerprint must reflect everything check() just
    # evaluated, the retrieved file-declared claims and the function's
    # own decorator/docstring claims, not only the explicit `claims=`
    # argument here. A fingerprint computed from a subset of what was
    # actually checked would make `mathema verify` see a false "form
    # changed" on the very next run (the claim set it merges independently
    # wouldn't match this record's stamped fingerprint).
    mats = _matrix_names_of(fn)
    explicit = [declare(claim(c, matrix_names=mats) if isinstance(c, str)
                        else c) for c in (claims or [])]
    merged = merge_entries(dict(declared), {"claims": explicit},
                           on_conflict="silent")
    rec.spec_path = record(rec, key=key, root=root, claims=merged["claims"],
                           grammar=declared.get("grammar", "mathema"), fn=fn)
    return rec


def load_ipython_extension(ip):
    """`%load_ext mathema` then:

        %%mathema
        def my_fn(x: list, alpha: float) -> float:
            ...

    runs the cell, then for every function it defines: writes its spec
    (check + record to .mathema/verified/) and displays the result inline.
    """
    import ast as _ast

    from IPython.display import display

    def mathema_cell(line, cell):
        ip.run_cell(cell)
        for node in _ast.parse(cell).body:
            if isinstance(node, _ast.FunctionDef):
                fn = ip.user_ns.get(node.name)
                if callable(fn):
                    display(write_spec(fn))

    ip.register_magic_function(mathema_cell, magic_kind="cell", magic_name="mathema")


_REGISTRY: dict = {}


def track_claims(fn):
    """Optional bare tag: track this function's claims over time.

    Entirely optional. Without it, everything still works: check, write_spec,
    claims.check, and the CLI operate on any function. What an untracked
    function loses is visibility in mathema.status(), the fresh-versus-stale
    sweep, because status can only report on functions it knows exist. Tag
    the functions whose claims you want watched; leave the rest alone.

    Mechanics, precisely:
      - runs once, at decoration time; the function object is returned
        unchanged (no wrapper, zero call overhead, stack traces untouched)
      - stamps ``fn.__mathema__ = {"key": ...}`` so tools and readers can see
        the tag by introspection
      - registers the function under its dotted key (module.qualname) in a
        weak registry, so `mathema.tagged()` and `mathema.status()` can find
        it; redefining the function in a notebook simply re-registers the key
    The tag carries no spec content: intent and claims live in the sidecar
    spec store (see `mathema.spec`), keeping code untouched by design.
    """
    import weakref

    from .authoring import _fn_key
    key = _fn_key(fn)
    fn.__mathema__ = {"key": key}
    _REGISTRY[key] = weakref.ref(fn)
    return fn


def tagged() -> dict:
    """Currently-alive @track_claims-tagged functions, keyed by dotted name."""
    out = {}
    for key, ref in list(_REGISTRY.items()):
        fn = ref()
        if fn is None:
            del _REGISTRY[key]
        else:
            out[key] = fn
    return out


def status(root: str = ".") -> str:
    """One line per tagged function: does a verified record exist, and is
    it fresh (its recorded form hash matches the code as it is now)?
    Freshness reads only the verified layer (.mathema/verified/), a declared
    claims file never carries an identity hash, so it can't answer this."""
    from .spec import load_verified

    verified = load_verified(root)
    lines = []
    for key, fn in sorted(tagged().items()):
        try:
            current = effective_facts(fn).form
        except SourceUnavailable:
            current = None
        rec = verified.get(key) or verified.get(fn.__name__)
        if rec is None:
            lines.append(f"  ∅ {key}: no verified record")
            continue
        stored = (rec["entry"].get("identity") or {}).get("form")
        from .identity import same_form
        state = ("fresh" if stored and same_form(stored, current)
                 else "stale (code changed since spec)" if stored else "no hash")
        lines.append(f"  {'✓' if state == 'fresh' else '✗'} {key}: {state} "
                     f"[{rec['source']}]")
    return "mathema status\n" + ("\n".join(lines) if lines else
                                 "  (no @track_claims-tagged functions alive)")


@dataclass
class DocstringReport:
    """The result of `docstring_report()`: the same loose best-practice
    checklist `mathema audit`'s `docs` column already scores
    (`inventory.docstring_quality()`), returned as a single object so it
    can be inspected or printed on its own for one function, e.g. in a
    notebook, without running the full `audit` CLI over a package."""
    name: str
    quality: dict

    def __repr__(self) -> str:
        from .inventory import docs_checklist

        q = self.quality
        header = (f"mathema.DocstringReport({self.name}) · "
                 f"{q['score']}/{q['applicable']} criteria met")
        return "\n".join([header] + [f"  {line}" for line in docs_checklist(q)])


def docstring_report(fn) -> DocstringReport:
    """Run the same loose docstring best-practice checklist `mathema
    audit`'s `docs` column scores, against just this one function,
    interactive/notebook-friendly, no package import or CLI needed.

        mathema.docstring_report(my_fn)
    """
    from .inventory import docstring_quality

    return DocstringReport(name=getattr(fn, "__name__", "callable"),
                           quality=docstring_quality(fn))
