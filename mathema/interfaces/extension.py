# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The surface a package registering through `mathema.capabilities`,
`mathema.claim_families`, or `mathema.mcp_tools` may import.

This is a different contract from the public API in `docs/api.md`. The
public API is what someone writing claims uses, and it moves with the
package's own version. The names here are the internals a registered
provider needs to do its work: source-text handling, loop-structure
classification, claim-text splitting, domain shapes, tier rendering,
and the conditioned lift. They are stated as a contract so that core
can refactor freely behind them and a provider finds out from a test
rather than from a traceback.

`SURFACE` names everything a provider may import, grouped by seam.
`CAPABILITY_PROTOCOLS` names what core calls back on a registered
provider, which is the same contract read in the opposite direction.
Both are plain data so that a provider's own test suite can check
itself against them without importing anything from mathema's tests.

`EXTENSION_API_VERSION` moves independently of the package version.
An added name or seam leaves it alone; a removal, rename, or changed
signature raises it. `docs/extending.md` states the policy in full.
"""
from __future__ import annotations

import inspect

from ..analysis import Facts as Facts
from ..analysis import LoopFact as LoopFact
from ..analysis import SourceUnavailable as SourceUnavailable
from ..analysis import analyze_source as analyze_source
from ..domain import bound_to_sympy_set as bound_to_sympy_set
from ..domain import domain_bound_from_json as domain_bound_from_json
from ..grammar import normalize as normalize
from ..grammar import parse_raises as parse_raises
from ..grammar import split_quantifier as split_quantifier
from ..grammar import split_relation as split_relation
from ..identity import local_names as local_names
from ..symbolic import ConditionedLift as ConditionedLift
from ..symbolic import lift_conditioned as lift_conditioned
from ..symbolic import bare_seq_name as bare_seq_name
from ..symbolic import classify_loop_header as classify_loop_header
from ..symbolic import diagnose_fold as diagnose_fold
from ..symbolic import seq_one_colon as seq_one_colon
from ..symbolic import strip_docstring as strip_docstring
from ..tiers import LOOP_KIND_LABEL as LOOP_KIND_LABEL
from ..tiers import Rendered as Rendered
from ..tiers import render_condition as render_condition
from ..tiers import render_loop_header as render_loop_header
from ..routes import verdict_ceiling as verdict_ceiling
from ..audit import build_index as build_index
from ..conjecture import evidence_rank as evidence_rank
from ..records import SUPPORTED_VERDICTS as SUPPORTED_VERDICTS
from ..inventory import function_dependencies as function_dependencies
from ..spec import load_declared as load_declared
from ..spec import load_verified as load_verified
from ..spec import save_verified_entry as save_verified_entry
from ..targets import Target as Target
from ..targets import TargetError as TargetError
from ..tiers import unparse_normalized as unparse_normalized
from ..domain import LanguageRef as LanguageRef
from ..languages import HAZARD_KINDS as HAZARD_KINDS
from ..languages import KINDS as KINDS
from ..languages import LEVELS as LEVELS
from ..languages import STRING_HAZARDS as STRING_HAZARDS
from ..languages import DefinedAnswer as DefinedAnswer
from ..languages import HazardValue as HazardValue
from ..languages import Language as Language
from ..languages import Problem as Problem
from ..languages import Refusal as Refusal
from ..languages import StringLanguage as StringLanguage
from ..languages import REFINEMENT_GROUP as REFINEMENT_GROUP
from ..languages import RefinedLanguage as RefinedLanguage
from ..languages import UnknownLanguage as UnknownLanguage
from ..languages import UnknownRefinement as UnknownRefinement
from ..languages import refinement_keys as refinement_keys
from ..languages import register_refinement as register_refinement
from ..languages import unregister_refinement as unregister_refinement
from ..languages import describe_language as describe_language
from ..languages import language_problems as language_problems
from ..languages import language_adaptors as language_adaptors
from ..languages import language_vocabulary as language_vocabulary
from ..languages import register_language as register_language
from ..languages import resolve_language as resolve_language
from ..languages import unregister_language as unregister_language
from ..claim_families import OutputPredicateFamily as OutputPredicateFamily
from ..claim_families import SafetyFamily as SafetyFamily
from ..claim_families import (_call_with_target, _pinned_float_env,
                              _probe_trials, _synth_other_params)
from ..symbolic import ProofResult as ProofResult
from ..probing import _fmt
from ..probing import sample_bound as sample_bound
from .._shrink import shrink as shrink
from ..koine.facts import sibling_scope as sibling_scope
from ..equivalence import BodyEquivalence as BodyEquivalence
from ..equivalence import prove_bodies_equal as prove_bodies_equal
from ..regular import Found as Found
from ..regular import InvalidTerm as InvalidTerm
from ..regular import KIND as KIND
from ..regular import VERSION as VERSION
from ..regular import alphabet_of as alphabet_of
from ..regular import atoms as atoms
from ..regular import bounds as bounds
from ..regular import canonical as canonical
from ..regular import canonical_text as canonical_text
from ..regular import MatchBudget as MatchBudget
from ..regular import contains as contains
from ..regular import matcher as matcher
from ..regular import shortest_member as shortest_member
from ..regular import find_member as find_member
from ..regular import is_definition as is_definition
from ..regular import term_hash as term_hash
from ..regular import validate as validate

from .runtime import POINT_RUNTIME_PROTOCOL as POINT_RUNTIME_PROTOCOL
from .runtime import PointRuntime as PointRuntime
from .runtime import RUNTIME_CAPABILITIES as RUNTIME_CAPABILITIES
from .runtime import runtime_problems as runtime_problems
from .._signatures import callable_signature

# the family trial helpers under their surface names: the trial loop a
# probe half reports through, the call that places the target value,
# the draw for the other arguments, a point's rendering, and the
# floating-point regime every hazard trial runs under
probe_trials = _probe_trials
call_with_target = _call_with_target
synth_other_params = _synth_other_params
format_point = _fmt
pinned_float_env = _pinned_float_env

EXTENSION_API_VERSION = 1

SURFACE: dict[str, tuple[str, ...]] = {
    # reading a function's own source and the names bound inside it
    "source_text": ("analyze_source", "SourceUnavailable",
                    "strip_docstring", "local_names"),
    # what a `for` loop's target and iterable actually look like
    "loop_structure": ("classify_loop_header", "bare_seq_name",
                       "seq_one_colon", "diagnose_fold"),
    # splitting claim text into its quantifier, relation, and sides
    "claim_text": ("normalize", "split_quantifier", "split_relation",
                   "parse_raises"),
    # domain bounds as JSON and as sympy sets
    "domain_shape": ("bound_to_sympy_set", "domain_bound_from_json"),
    # per-node text for the tier ladder, and the pair it returns
    "rendering": ("render_loop_header", "render_condition", "Rendered",
                  "unparse_normalized", "LOOP_KIND_LABEL"),
    # the lift with its raise guards and branch structure kept
    "lift_structure": ("ConditionedLift", "lift_conditioned"),
    # the runtime contract: what a target provider owes and what a
    # verdict can reach given its capabilities (interfaces.runtime)
    "runtime": ("PointRuntime", "POINT_RUNTIME_PROTOCOL",
                "RUNTIME_CAPABILITIES", "runtime_problems",
                "verdict_ceiling"),
    # the neutral facts record a frontend constructs (tree is
    # frontend-private and optional; see the Facts docstring)
    "facts_ir": ("Facts", "LoopFact"),
    # what a target resolver builds and raises
    "targets": ("Target", "TargetError"),
    # what a record-consuming product reads: one-deep callee edges,
    # the two claim stores, and project membership (the export@1
    # charter's inputs, stated here so the freeze covers them)
    "inventory": ("function_dependencies",),
    "store": ("load_declared", "load_verified", "save_verified_entry"),
    "index": ("build_index",),
    # how strongly a positive verdict was reached, for capping derived
    # evidence at the strength it rides on
    "evidence": ("evidence_rank", "SUPPORTED_VERDICTS"),
    # language domains: the protocol a language satisfies, the kit that
    # builds one, the registry a package serves, and the hazard corpus
    # a package lexicon: the group it registers under, the shape it is
    # read into, and the checks mathema's own lexicon is held to
    "lexicon": ("LEXICON_GROUP", "LexiconSource", "lexicon_source", "lexicon_problems",
                "write_lexicon_golden"),
    "languages": ("Language", "LanguageRef", "StringLanguage", "Problem",
                  "HazardValue", "KINDS", "LEVELS", "HAZARD_KINDS",
                  "STRING_HAZARDS", "language_problems",
                  "register_language", "unregister_language",
                  "resolve_language", "describe_language",
                  "language_vocabulary", "UnknownLanguage", "language_adaptors",
                  "RefinedLanguage", "register_refinement", "unregister_refinement",
                  "refinement_keys", "UnknownRefinement", "REFINEMENT_GROUP",
                  "Refusal", "DefinedAnswer"),
    # assembling a claim family: the two kits, the proof result a derive
    # half returns, and the trial loop a probe half reports through
    "families": ("SafetyFamily", "OutputPredicateFamily", "ProofResult",
                 "probe_trials", "call_with_target", "synth_other_params",
                 "format_point", "pinned_float_env"),
    # drawing a member of any declared bound, and shrinking a witness
    "sampling": ("sample_bound", "shrink"),
    # a lifted body's calls to the other functions of its program,
    # bound to the documents or callables the caller supplies
    "body_scope": ("sibling_scope",),
    # two lifted bodies compared on a domain by the derive rungs, and
    # the rung and witness it answers with
    "body_equivalence": ("prove_bodies_equal", "BodyEquivalence"),
    # regular-language terms, the definition a text language states:
    # its schema, canonical form and hash, membership without a solver,
    # and the one question core asks a solver of them (all :draft)
    "language_terms": ("Found", "InvalidTerm", "KIND", "VERSION", "alphabet_of", "atoms",
                       "bounds", "canonical", "canonical_text", "MatchBudget", "contains",
                       "matcher", "shortest_member", "find_member", "is_definition",
                       "term_hash", "validate"),
}

# What core calls on a registered capability provider: the attribute it
# must expose, mapped to the keyword-only parameters core passes. A
# provider missing a member, or refusing one of these keywords, breaks
# the call site that looks it up through `mathema._providers`.
#: Empty since the describe_diagram hook was retired: core renders the
#: tier ladder itself and calls no provider for it.
#:
#: Diagramming from outside is still fully supported, and does not need
#: an entry here. A third party draws whatever it likes from the
#: `rendering`, `loop_structure` and `source_text` seams above, node
#: labels, loop shapes and the alpha-renamed tree. What is gone is only
#: the ability to *replace* core's own output, which made what
#: `describe` printed depend on which packages happened to be installed.
#:
#: `symbology` remains a registered capability core calls into, and its
#: protocol has never been declared here, the obvious next entry.
CAPABILITY_PROTOCOLS: dict[str, dict[str, tuple[str, ...]]] = {}


def capability_problems(provider: object, capability: str) -> list[str]:
    """Intent:
        Every way `provider` fails to satisfy `capability`'s protocol,
        as human-readable strings. An empty list means it conforms.
        A provider is normally a module, but anything with the right
        attributes passes.

    Raises:
        KeyError: `capability` is not in `CAPABILITY_PROTOCOLS`.
    """
    protocol = CAPABILITY_PROTOCOLS[capability]
    problems: list[str] = []
    for member, keywords in protocol.items():
        target = getattr(provider, member, None)
        if target is None:
            problems.append(f"{capability}: missing {member!r}")
            continue
        if not callable(target):
            problems.append(f"{capability}: {member!r} is not callable")
            continue
        if not keywords:
            continue
        try:
            params = callable_signature(target).parameters
        except (TypeError, ValueError):
            continue
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        for keyword in keywords:
            if keyword not in params:
                problems.append(
                    f"{capability}: {member!r} does not accept {keyword!r}")
    return problems


__all__ = [
    "EXTENSION_API_VERSION", "SURFACE", "CAPABILITY_PROTOCOLS",
    "capability_problems",
    *(name for names in SURFACE.values() for name in names),
]

#: the surface names the lexicon modules provide, imported on first
#: read (a lexicon defines example functions, so importing it is work
#: this module does not do on a package's behalf)
_LEXICON_NAMES = {
    "LEXICON_GROUP": "lexicon", "LexiconSource": "lexicon",
    "lexicon_source": "lexicon", "lexicon_problems": "lexicon_checks",
    "write_lexicon_golden": "lexicon_checks",
}


def __getattr__(name: str):
    module = _LEXICON_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(f"mathema.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted(set(globals()) | set(_LEXICON_NAMES))
