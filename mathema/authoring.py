# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Two more claim-authoring surfaces, per declared-schema.md's "this YAML is
the interchange shape, not the only way to author a claim": a decorator, and
a structured block inside a function's own docstring. Both are declared
claims (asserted before anything runs), so both funnel through the same
`spec.declare()` shape a hand-written `claims.yaml` already produces,
nothing downstream (merge-by-name, `claims_fingerprint()`, `entry_claims()`)
needs to know which surface a claim came from.

`load_declared()` only ever sees files on disk; it has no way to see claims
living on a function object. `declared_from_function()` reads the two
in-process surfaces and merges them; `resolve_declared()` folds that
function-level layer underneath whatever `load_declared()` finds on disk,
file wins per claim name, so a claims.yaml entry can always override a
decorator or docstring claim without editing code.
"""
from __future__ import annotations

import re
import typing
import weakref

from .analysis import _read_block
from .conjecture import claim as _claim
from .spec import declare as _declare
from ._signatures import callable_signature

#: the wrappers `enforce_domain` and `enforce_dimensions` built, which
#: check every call before the body runs
_ENFORCING_WRAPPERS: "weakref.WeakSet" = weakref.WeakSet()


def _built_by_enforcement(fn) -> bool:
    """Whether `fn` is a wrapper `enforce_domain` or
    `enforce_dimensions` built, so its own check rejects every call
    outside the declared domain or shape before the body runs."""
    try:
        return fn in _ENFORCING_WRAPPERS
    except TypeError:
        return False


def _fn_key(fn) -> str:
    """The dotted key claims are filed under: module.qualname, or bare
    qualname for functions defined at the top level of a script/notebook
    (module in ("", "__main__")), the same convention `write_spec()` and
    `track_claims()` already use, so a decorator/docstring claim files
    under the same key a file-declared entry or a verified record would."""
    mod = getattr(fn, "__module__", "") or ""
    qual = getattr(fn, "__qualname__", getattr(fn, "__name__", "callable"))
    return qual if mod in ("", "__main__") else f"{mod}.{qual}"


def _authored_tag(fn, surface: str) -> str:
    """`module.qualname:decorator:L<lineno>` (or `:docstring:...`), the
    origin-reference string a claim's `authored.ref` carries (the
    verified-shape schema's worked example). `co_firstlineno` is used rather
    than `inspect.getsourcelines()` because it needs no source file to be
    readable (a doc-only/compiled callable would raise there) and, unlike
    `getsourcelines`, resolves to the `def` line consistently regardless of
    how many decorators sit above it. A callable standing for a function
    another frontend read gets no line: its own is a wrapper's."""
    from .analysis import foreign_body
    lineno = (None if foreign_body(fn)
              else getattr(getattr(fn, "__code__", None), "co_firstlineno", None))
    key = _fn_key(fn)
    return f"{key}:{surface}:L{lineno}" if lineno else f"{key}:{surface}"


def _authored_entry(fn, surface: str, *, ref_surface: str | None = None) -> dict:
    """A declared claim's `authored` object: the authoring-surface kind
    plus the origin reference that traces the claim to its definition
    site. Only `surface` is required by the record schema; `ref` is the
    line-level attribution this tool can always compute for code-borne
    surfaces. A tool-extracted claim (enforce_domain's rejection claim,
    say) keeps `surface: decorator` and names its mechanism in the ref."""
    return {"surface": surface,
            "ref": _authored_tag(fn, ref_surface or surface)}


def claims(*items, source: str = "decorator"):
    """Stamp claims directly onto a function, as declared-dict data (not a
    wrapper): the function object is returned unchanged, same zero-overhead
    precedent as `track_claims`.

        @claims("f(-x) == -f(x)", "f(x) >= 0")
        def my_fn(x): ...

        @claims(claim("f(x) == g(x)", route="derive"))
        def my_fn2(x): ...

    Each item is either a law string (parsed via `conjecture.claim()`,
    exactly like `entry_claims()`/`check_conjectures()` already accept
    mixed string/Conjecture input elsewhere) or an already-built
    `Conjecture`. Every item normalizes to a Conjecture, then to
    declared-schema.md's dict shape via `spec.declare()`, with an
    `authored` provenance field added. Stacking `@claims` more than once
    on the same function merges by claim name; the decorator closest to
    `def` (applied first) loses ties, since the outer decorator's claims
    are what a reader sees applied last, right above the signature.
    """
    def decorator(fn):
        from .types import matrix_param_names
        tag = _authored_entry(fn, "decorator")
        mats = matrix_param_names(fn)
        declared = []
        from .conjecture import InvalidConjecture
        for item in items:
            try:
                cj = (_claim(item, source=source, matrix_names=mats)
                      if isinstance(item, str) else item)
            except InvalidConjecture as e:
                raise InvalidConjecture(
                    f"{e} (declared on {fn.__module__}.{fn.__qualname__})"
                ) from e
            d = _declare(cj)
            d["authored"] = tag
            declared.append(d)
        existing = list(getattr(fn, "__mathema_claims__", []) or [])
        by_name = {c.get("name"): c for c in existing}
        by_name.update({c.get("name"): c for c in declared})
        fn.__mathema_claims__ = list(by_name.values())
        return fn
    return decorator


# ---------------------------------------------------------------------------
# The docstring surface
#
# Syntax: a "Claims:" block, Google/Napoleon-style (one header line
# ending in `:`) rather than intent.py's numpydoc dash-underline
# sections; a claims block is list-like, one claim per line, not
# prose, so the dash-underline's second line of typing buys nothing;
# `Claims:` also stays invisible to intent.py's own section parser
# (which only looks for dash-underlined headers), so the two coexist
# in the same docstring without either misreading the other's block.
# One claim per line, flush-indented under the header,
# `name [route]: statement`. `route` is optional (defaults to "best": derive when it can, probe otherwise).
# `statement` is handed to conjecture.claim() unchanged, so it accepts the
# full existing law grammar including an inline domain quantifier:
#
#     def my_fn(x: float) -> float:
#         """One-line summary.
#
#         Claims:
#             odd: f(-x) == -f(x)
#             nonneg [derive]: f(x) >= 0
#             exact [derive:math_only]: f(x) - f(x) == 0
#             bounded: for x in [0, 1], f(x) <= 1
#         """
# ---------------------------------------------------------------------------

_CLAIMS_HEADER = "claims:"
_CLAIM_LINE = re.compile(
    r"^\s*(?P<name>[A-Za-z_]\w*)"
    r"(?:\s*\[\s*(?P<route>derive:math_only|derive|probe)\s*\])?"
    r"\s*:\s*(?P<statement>.+?)\s*$"
)


def parse_docstring_claims(doc: str,
                           matrix_names: frozenset = frozenset(),
                           owner: "str | None" = None) -> list[dict]:
    """Parse a `Claims:` block out of a docstring into declared-dict shape
    (the same shape `spec.declare()` produces). No `Claims:` section, or an
    empty/missing docstring, returns `[]`, never an error; most docstrings
    have no claims in them at all. `matrix_names` are the function's
    matrix parameters (from its signature), so a docstring claim reads
    the matrix sugar (`A^T`, `|A|`) the right way, exactly as
    `check_conjectures` resolves it at adjudication time.

    A claim line that does not parse raises InvalidConjecture naming the
    claim, the docstring, and `owner` (the function's dotted key) when
    given, with the parser's message."""
    from .conjecture import InvalidConjecture
    lines = _read_block(doc, _CLAIMS_HEADER)
    if lines is None:
        return []
    out: list[dict] = []
    where = (f"the docstring Claims: block of {owner}" if owner
             else "a docstring Claims: block")
    for line in lines:
        m = _CLAIM_LINE.match(line)
        if m is None:
            continue   # not a recognizable claim line; skip, don't error
        try:
            cj = _claim(m.group("statement"), name=m.group("name"),
                        route=m.group("route") or "best", source="docstring",
                        matrix_names=matrix_names)
        except InvalidConjecture as e:
            raise InvalidConjecture(
                f"claim {m.group('name')!r} in {where} does not parse ({e})"
            ) from e
        out.append(_declare(cj))
    return out


# ---------------------------------------------------------------------------
# Merge: function-level (decorator + docstring) → combined with the file
# layer, at the precedence load_declared() already implements for files.
# ---------------------------------------------------------------------------

def declared_from_function(fn) -> list[dict]:
    """Every claim declared directly on a live function object: decorator
    claims (`fn.__mathema_claims__`) plus docstring claims (parsed from
    `analysis.docstring_of(fn)`), merged by claim name.

    Precedence: **decorator wins over docstring** on a name collision. The
    decorator is structured data, parsed once at decoration time, the same
    moment a syntax error in a law string would surface as an exception
    right at import; while the docstring block is prose a reader can edit
    without re-running anything. Structured-and-eagerly-checked beats
    freeform-and-silently-stale, so the decorator's version of a claim with
    the same name is treated as the more deliberate statement of the two.
    Docstring-only claims (no decorator claim of that name) still pass
    through untouched.

    A claim's `authored` field is filled in with a `:docstring:` provenance
    tag for entries that don't already carry one from `claims()` (i.e.
    docstring-only claims); decorator claims keep the tag `claims()` set at
    decoration time.
    """

    from .analysis import docstring_of
    from .types import matrix_param_names
    doc_claims = parse_docstring_claims(docstring_of(fn),
                                        matrix_param_names(fn),
                                        owner=_fn_key(fn))
    decorator_claims = list(getattr(fn, "__mathema_claims__", []) or [])
    tag = _authored_entry(fn, "docstring")
    for c in doc_claims:
        c.setdefault("authored", dict(tag))

    by_name = {c.get("name"): c for c in doc_claims}
    by_name.update({c.get("name"): c for c in decorator_claims})
    return list(by_name.values())


def resolve_declared(fn, key: str | None = None, root: str = ".", *,
                     file_entry: dict | None = None) -> dict:
    """The full declared entry for `fn`, at the correct three-surface
    precedence: file-declared claims (`load_declared()`, from
    `*.claims.yaml`/`claims/*.yaml`/`claimspec.yaml` on disk) win per claim
    name over decorator/docstring claims declared directly on the function.
    Function-level authorship is the lowest-precedence declared source,
    exactly mirroring `load_declared()`'s own shallow-file-loses-to-
    deep-file rule, just one layer further out: a hand-written claims file
    is the most deliberate, most reviewable place to override a claim, so
    it always gets the last word.

    Returns a `{"claims": [...]}`-shaped entry, ready for
    `spec.entry_claims()`. Reuses `spec.merge_entries()` (claims-merge-by-
    name, already correct) rather than reimplementing that merge here.
    A caller that already holds the file-side entry (a sweep that loaded
    the whole declared store once, or an explicit claim list standing in
    for one) passes it as `file_entry` instead of `key`/`root`, the
    same merge at the same precedence, without a per-function store
    re-read. This is the ONE place function-declared claims merge with
    an overlay; the pattern used to be open-coded at six call sites.
    """
    from .spec import merge_entries, load_declared

    func_entry = {"claims": declared_from_function(fn)}
    if file_entry is None:
        file_entry = load_declared(root).get(key, {}).get("entry", {})
    return merge_entries(func_entry, file_entry)


def retrieve(fn_or_key, root: str = ".", *, store: dict | None = None) -> dict:
    """The one read entry point for the declared layer: the full declared
    entry for a function, with the file store joined in.

        retrieve(my_fn)                      # cwd project store
        retrieve(my_fn, root=repo_root)
        retrieve("pkg.mod.fn", root=repo_root)

    Accepts the live function object or its dotted key (a key is
    resolved to the function through `targets`, so decorator/docstring
    surfaces still contribute). The result is `resolve_declared()`'s
    merge at the documented precedence; file-declared claims win per
    name over decorator/docstring claims, shaped `{"claims": [...]}`
    and ready for `check(declared=...)` or `spec.entry_claims()`.

    `check()` itself never reads the filesystem; this function is the
    IO boundary, and every caller that wants the file surface joins it
    explicitly through here. A sweep that already loaded the whole
    declared store once passes it as `store` (the mapping
    `spec.load_declared()` returns) to skip the per-function re-read.
    The store layout under `root` is this function's implementation
    detail, so a different storage location later changes only here.
    """
    if callable(fn_or_key):
        fn, key = fn_or_key, _fn_key(fn_or_key)
    else:
        from .targets import resolve_function
        key, fn = resolve_function(str(fn_or_key), root)
    if store is None:
        from .spec import load_declared
        store = load_declared(root)
    file_entry = (store.get(key) or {}).get("entry", {})
    entry = resolve_declared(fn, file_entry=file_entry)
    from .concepts import dismissed_concepts
    dismissed = dismissed_concepts(root, key)
    if dismissed:
        # curation from .mathema/meta rides the declared entry's meta
        entry = dict(entry)
        meta = dict(entry.get("meta") or {})
        meta.setdefault("mathema.concepts_dismissed", dismissed)
        entry["meta"] = meta
    return entry


def materialize_declared(fn, key: str, root: str = ".") -> str:
    """Write `fn`'s decorator/docstring-derived declared claims, NOT the
    file-merged result of resolve_declared(), just what lives on the live
    function object, to `.mathema/declared/<key>.yaml`, mirroring how
    `spec.record()` writes the machine-verified layer under
    `.mathema/verified/<key>.yaml`.

    This file exists for cross-tool/cross-language interchange and human
    inspection (a decorator or a docstring block is Python-only; the YAML
    it produces is the portable shape any conformant tool can read). It is
    not consulted by `resolve_declared()` or `declared_from_function()`,
    which read the live function directly, regenerate this file as often
    as convenient, and never hand-edit it.
    """
    from .spec import declared_dir, record_path, write_yaml

    entry = {"claims": declared_from_function(fn)}
    path = record_path(declared_dir(root), key)
    return write_yaml(path, {key: entry},
                      header=f"machine-generated from decorator/docstring claims "
                             f"on {key}; regenerated on every "
                             f"materialize_declared() call, not meant for "
                             f"hand-editing")


# ---------------------------------------------------------------------------
# Enforcement, not declaration
#
# Every surface above stamps a *claim* onto a function without touching how
# it runs; claims() famously returns fn unchanged. enforce_domain() is a
# different kind of thing on purpose: audit --deriv-report and the
# domain_enforced[...] probe (strict=True) both exist to *find* a function
# that silently accepts an out-of-domain parameter instead of guarding
# against it, but neither one fixes that gap, only reports it. This is the
# fix: a real wrapper that turns a declared domain into a runtime check,
# without editing the function body to add it by hand.
# ---------------------------------------------------------------------------

class DimensionError(ValueError):
    """An argument's or a result's shape breaks what `enforce_dimensions()`
    guards. `at_exit` says the result broke the return marker after the
    body ran, rather than an argument breaking a shape at entry."""

    def __init__(self, message: str, *, at_exit: bool = False):
        super().__init__(message)
        self.at_exit = at_exit


class DomainError(ValueError):
    """A parameter's actual value, or a domain declaration itself,
    conflicts with a function's own declared domain, raised by
    `enforce_domain()`, both at decoration time (two declared claims,
    or an explicit `domain=` and a declared claim, disagree about the
    same parameter's interval) and at call time (a real argument value
    falls outside it). One specific, catchable type for both, rather
    than a generic ValueError a caller can't distinguish from an
    unrelated one, still a ValueError underneath, so existing
    `except ValueError` handling keeps working unchanged."""


class RangeError(ValueError):
    """A function's result falls outside the range `enforce_range()`
    guards: the range its return annotation, its own claims or an exit
    assert on the returned value state. A ValueError, beside
    `DomainError` (an argument outside the domain) and `DimensionError`
    (a shape that does not fit)."""


class MissingValueError(DomainError):
    """An output that does not carry the input's holes the way a
    function's policy claim says (`drops`, `propagates`), found at exit
    by `enforce_domain()`. The message names the parameter and the
    member."""


def _policies_from_declared_claims(fn, key: str | None, root: str) -> list:
    """The policy claims declared on `fn` (decorator, docstring, and a
    claims file when `key` is given), parsed."""
    from .policy import parse_policy
    entries = declared_from_function(fn)
    if key is not None:
        from .spec import merge_entries, load_declared
        file_entry = load_declared(root).get(key, {}).get("entry", {})
        entries = merge_entries({"claims": entries}, file_entry)["claims"]
    out = []
    for c in entries:
        found = parse_policy(str(c.get("statement") or c.get("law") or ""))
        if found is not None and found.behaviour:
            out.append(found)
    return out


def _policy_guard(fn, policies: list, arguments: dict) -> "BaseException | None":
    """The exception a policy that says f raises on a missing or absent
    input raises for a call's arguments, or None: the type the policy
    names (`DomainError` where it names none), with one sentence naming
    the parameter and the member."""
    from .policy import _members_in, _premise_holds
    for pol in policies:
        if pol.behaviour != "raises" or not _premise_holds(pol.premise, arguments):
            continue
        for p in ([pol.parameter] if pol.parameter else list(arguments)):
            if p not in arguments:
                continue
            value = arguments[p]
            if pol.kind == "absent":
                if value is None:
                    return _refusal(fn, pol.exception, f"{p} is None")
                continue
            held = _members_in(value, "missing")
            hit = [m for m in held if pol.member in (None, m)]
            if not hit:
                continue
            from ._missing_words import _in_slot
            article = "an" if hit[0][:1] in "aeiouAEIONS" else "a"
            what = (f"{p} holds {article} {hit[0]} slot" if _in_slot(value)
                    else f"{p} is {hit[0]}")
            return _refusal(fn, pol.exception, what)
    return None


def _refusal(fn, exception: "str | None", because: str) -> BaseException:
    """The exception `enforce_domain` raises for a refused input: the
    named type, looked up among the builtins, then f's module, then the
    module a dotted name imports, or `DomainError` when none is named or
    the name is not an exception."""
    from .policy import _exception_type
    kind = _exception_type(exception, getattr(fn, "__globals__", {}) or {}) \
        if exception else None
    if not (isinstance(kind, type) and issubclass(kind, BaseException)):
        kind = DomainError
    return kind(f"enforce_domain is active and raised {kind.__name__} because {because}")


def _policy_exit(policies: list, arguments: dict, output) -> "str | None":
    """Why a call's output breaks a `drops` or `propagates` policy, or
    None: the output's no-value slots counted against the input's."""
    from ._missing_policy import classify_call
    from ._missing_words import point_shown, value_shown
    from .policy import _members_in, _premise_holds, policy_text
    for pol in policies:
        if pol.behaviour not in ("drops", "propagates") \
                or not _premise_holds(pol.premise, arguments):
            continue
        for p in ([pol.parameter] if pol.parameter else list(arguments)):
            if p not in arguments:
                continue
            value = arguments[p]
            held = (["None"] if value is None else []) if pol.kind == "absent" \
                else _members_in(value, "missing")
            if not [m for m in held if pol.member in (None, m)]:
                continue
            did = classify_call({p: value}, output)
            if did != pol.behaviour:
                what = "the hole" if pol.kind == "missing" else "the absence"
                verb = {"drops": f"dropping {what}", "propagates": f"propagating {what}",
                        "converts": f"converting {what}",
                        "introduces": "with a missing value it was not given"}.get(did, did)
                return (f"at {point_shown({p: value})} f returned {value_shown(output)}, "
                        f"{verb}, but its policy says {pol.behaviour} "
                        f"({policy_text(pol)})")
    return None


def _domain_from_declared_claims(fn, key: str | None, root: str) -> dict:
    """Every `for p in ...`-quantified domain already declared on `fn`'s
    own claims (decorator, docstring, and, if `key` is given, a
    claims.yaml file too, via `resolve_declared()`), collapsed to a
    single `{param: bound}` dict. This is `enforce_domain()`'s real
    source of truth: a claim's own stated domain and the runtime guard
    both come from here, never two independently-typed copies. Every
    stored shape is read back with `domain_bound_from_json`: an
    interval (the `{"lo", "hi", ...}` dict or the legacy `[lo, hi]`
    list), `"Z"`/`"N"`, a discrete set, and a composite `Domain` (a
    union, an exclusion such as `\\ {∅}`, an explicit base type).
    Raises immediately if two declared claims disagree on the same
    parameter's domain; that disagreement is exactly the kind of
    divergence this function exists to catch before it reaches a
    runtime guard."""
    from .domain import domain_bound_from_json

    entries = declared_from_function(fn)
    if key is not None:
        from .spec import merge_entries, load_declared
        file_entry = load_declared(root).get(key, {}).get("entry", {})
        entries = merge_entries({"claims": declared_from_function(fn)},
                                 file_entry)["claims"]
    out: dict = {}
    for c in entries:
        for p, stored in (c.get("domain") or {}).items():
            bound = domain_bound_from_json(stored)
            if p in out and out[p] != bound:
                raise DomainError(
                    f"enforce_domain(): declared claims on {fn.__name__!r} "
                    f"disagree on {p!r}'s domain ({out[p]} vs {bound})")
            out[p] = bound
    return out


_NAMED_TYPES = frozenset({"Z", "N", "R"})


def _explicit_bound(bounds):
    """Intent:
        An explicit `enforce_domain` bound in the shape the domain
        checks read: a plain tuple or list of exactly two real numbers
        is the closed interval between them; any other set, list or
        tuple is the finite set of its members, whatever they are; a
        string is read in the domain grammar (`"(0, 1]"`,
        `"[-1, -0.5] ∪ [0.5, 3]"`), a bare `"Z"`, `"N"` or `"R"` staying
        the named type. Any other shape (an `Interval`, a `Domain`) is
        returned unchanged.

    Raises:
        DomainError: a string the domain grammar cannot read.
    """
    import numbers
    if isinstance(bounds, (set, frozenset)):
        return frozenset(bounds)
    if type(bounds) in (list, tuple):
        if len(bounds) == 2 and all(
                isinstance(v, numbers.Real) and not isinstance(v, bool)
                for v in bounds):
            return tuple(bounds)
        return frozenset(bounds)
    if isinstance(bounds, str) and bounds.strip() not in _NAMED_TYPES:
        from .conjecture import claim
        try:
            return claim(f"for _value in {bounds}, f(_value) == f(_value)"
                         ).domain["_value"]
        except Exception as e:
            raise DomainError(
                f"enforce_domain(): cannot read the domain {bounds!r}: give "
                "an interval as two numbers, (lo, hi), or as text in the "
                "domain grammar, '(0, 1]' or '[-1, -0.5] ∪ [0.5, 3]'; a set, "
                "list or tuple of values for a finite set; or a named type, "
                "'Z', 'N' or 'R'") from e
    return bounds


#: the likeness the guard reads from each parameter kind
#: `analysis.annotation_kind` reads from an annotation, and from each kind
#: `conjecture._BASE_TYPE_KIND` reads from a number set
_ANNOTATION_LIKENESS = {"scalar": "number", "int": "number", "complex": "number",
                        "bool": "flag", "string": "text", "sequence": "sequence",
                        "dict": "mapping"}

#: the likeness of the members of a language, by the member kind
#: `conjecture.language_kind` reads; any other kind (a record, a row, a
#: table, an object) is "other", its members judged by the language
_LANGUAGE_LIKENESS = {"string": "text", "sequence": "sequence"}

#: each likeness as a refusal names it, then absence; an argument of
#: none of these is named by its type
_LIKENESS_WORDS = {"number": "a number", "flag": "a flag", "text": "text",
                   "sequence": "a sequence", "mapping": "a mapping",
                   "absent": "absent"}

#: (given, taken): an argument of the first likeness that a parameter
#: taking the second also takes; none, so a bool is not a number and a
#: number is not a flag
_COERCIONS: frozenset = frozenset()

#: what a for_each number parameter takes, as a refusal names it
_FOR_EACH_WORDS = "a number, or numbers for each"

#: the collections a for_each number parameter takes, each element
#: judged as a number (`_collection_elements`), as the likeness row's
#: `each_of` names them
_FOR_EACH_COLLECTIONS = ("list", "tuple", "AbstractVec", "0-d or 1-d array",
                         "Series")

#: the same collections as a refusal of another iterable names them
_FOR_EACH_TAKEN = ("a list, a tuple, an AbstractVec, or a numpy or pandas "
                   "array or Series")

#: the missing values the likeness guard lets through whatever likeness
#: a parameter takes (`_missing_marker`), as a whole argument or as an
#: element of a for_each collection: nan (a float, a complex, a Decimal
#: or a numpy floating or complex scalar holding nan), NA (pandas NA),
#: NaT (pandas NaT), numpy NaT (a numpy `datetime64` or `timedelta64`
#: holding NaT) and missing (a hole sentinel). Each goes on to the
#: domain, which refuses it only where it excludes the missing values
_LIKENESS_EXEMPT = ("NA", "NaT", "missing", "nan", "numpy NaT")

#: the exemption as the likeness row's sketch states it
_LIKENESS_EXEMPT_WORDS = ("except a missing value (nan, NA, NaT, numpy NaT "
                          "or a hole), "
                          "which only a domain that excludes it refuses")


class _Held(typing.NamedTuple):
    """What the likeness guard holds one parameter to: the likenesses
    it takes (`likeness`), whether it admits None (`admits_none`),
    whether it takes a collection of numbers (`for_each`), whether a
    None element of one is declared (`element_none`), the classes of a
    union whose instances it takes (`classes`), and the annotation's
    text (`written`, empty without one)."""
    likeness: frozenset
    admits_none: bool
    for_each: bool
    element_none: bool
    classes: tuple = ()
    written: str = ""


def _missing_marker(value) -> bool:
    """Intent:
        Whether `value` is a missing value the likeness guard lets
        through (`_LIKENESS_EXEMPT`): a float, a complex or a Decimal
        holding nan, a subclass of one included and read by the value
        it holds; a numpy floating or complex scalar holding nan; a
        numpy `datetime64` or `timedelta64` holding NaT, of any unit,
        told only when numpy is imported already; pandas NA or pandas
        NaT, told by identity and only when pandas is imported already;
        or a hole sentinel. A value unequal to itself for any other
        reason, an array holding nan, a numpy date that is not NaT, and
        an object whose type is only named like one of pandas' are not.
    """
    import cmath
    import decimal
    import math
    import sys

    from .domain import is_hole_sentinel
    if is_hole_sentinel(value):
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, complex):
        return cmath.isnan(value)
    if isinstance(value, decimal.Decimal):
        return decimal.Decimal.is_nan(value)
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, (numpy.floating,
                                                numpy.complexfloating)):
        return bool(numpy.isnan(value))
    if _dated(value):
        return bool(numpy.isnat(value))
    pandas = sys.modules.get("pandas")
    if pandas is None:
        return False
    absent = object()
    return any(value is getattr(pandas, name, absent) for name in ("NA", "NaT"))


def _named_by_type(value) -> bool:
    """Whether a refusal names `value` by its type although it has a
    shape of no axes: a numpy scalar (`datetime64`, `timedelta64`) or
    numpy's masked constant (`np.ma.masked`)."""
    import sys
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.generic):
        return True
    masked = sys.modules.get("numpy.ma.core")
    return masked is not None and isinstance(value, masked.MaskedConstant)


def _dated(value) -> bool:
    """Whether `value` is a numpy `datetime64` or `timedelta64`."""
    import sys
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, (numpy.datetime64,
                                                    numpy.timedelta64))


def _iterated(value) -> bool:
    """Whether `enforce_domain` reads `value` as a sequence: a list or
    a tuple, or any other iterable that is not a string, bytes or a
    dict."""
    return isinstance(value, (list, tuple)) or (
        hasattr(value, "__iter__") and not isinstance(value, (str, bytes, dict)))


def _table(value) -> bool:
    """Whether `value` is a pandas or polars value of more than one
    axis (a DataFrame), which iterates over its column labels or its
    columns rather than its values."""
    if type(value).__module__.split(".", 1)[0] not in ("pandas", "polars"):
        return False
    ndim = getattr(value, "ndim", None)
    if isinstance(ndim, int):
        return ndim > 1
    shape = getattr(value, "shape", ())
    return isinstance(shape, tuple) and len(shape) > 1


def _collection_elements(value) -> "list | None":
    """Intent:
        The elements one level down of a collection a for_each
        parameter takes: a list, a tuple, an `AbstractVec`, or an array
        or Series of numpy, pandas or polars (a 0-d array is its one
        element, a 2-D array its rows). None for anything else, a
        DataFrame (`_table`) included.
    """
    from .runtime_types import AbstractVec
    if isinstance(value, AbstractVec):
        return list(value.values)
    if isinstance(value, (list, tuple)):
        return list(value)
    if _table(value):
        return None
    ndim = getattr(value, "ndim", None)
    if isinstance(ndim, int) and type(value).__module__.split(".", 1)[0] \
            in ("numpy", "pandas", "polars"):
        return [value.item()] if ndim == 0 else list(value)
    return None


def _annotation_likeness(annotation, default) -> "tuple[frozenset | None, bool, tuple]":
    """Intent:
        The likenesses a parameter's annotation declares, with whether it
        admits None and the classes of a union whose instances it takes:
        `({"number"}, False, ())` for `float`, `({"sequence"}, True, ())`
        for `Optional[list[float]]`, `({"number", "text"}, False, ())`
        for `float | str`, `({"number"}, False, (Unset,))` for
        `float | Unset`. Each likeness is read from a type's outer
        constructor alone by `analysis.annotation_kind`, so `list[float]`
        is a sequence whatever its elements, and a union (`X | Y`,
        `Union[X, Y]`, either inside `Optional` or written as a string)
        declares the likenesses of all its members. A member of a union
        that is a class of no likeness (a class of the user's own,
        `bytes`) is taken by isinstance, a subclass included. None is
        admitted by `Optional[X]`, a None member of a union or a default
        of None. The likenesses are None when the annotation declares
        none: no annotation, `Any`, `object`, a `Literal`, a class alone,
        or a union with `Any`, `object`, a `Literal` or another member
        that is not a class. A string annotation is resolved where the
        function is defined; one that cannot be is read as text, so a
        union with a class it cannot resolve is unchecked.
    """
    import inspect
    import types

    from ._annotation_text import annotation_text
    if annotation is inspect.Parameter.empty:
        return None, default is None, ()
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        members = typing.get_args(annotation)
        present = [m for m in members if m is not type(None)]
        admits_none = len(present) < len(members) or default is None
        if len(present) > 1:
            found: set = set()
            classes: list = []
            for member in present:
                held, none = _text_likeness(annotation_text(member).strip().lower())
                if held is not None:
                    found |= held
                    admits_none = admits_none or none
                elif isinstance(member, type) and member not in (object, typing.Any):
                    classes.append(member)
                else:
                    return None, admits_none, ()
            return frozenset(found), admits_none, tuple(classes)
    likeness, admits_none = _text_likeness(annotation_text(annotation).strip().lower())
    return likeness, admits_none or default is None, ()


def _text_likeness(text: str) -> "tuple[frozenset | None, bool]":
    """The likenesses an annotation's lowercased source text declares,
    and whether it admits None, as `_annotation_likeness` reads them."""
    from .analysis import _top_level_split, annotation_kind
    admits_none = False
    while True:
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
            text = text[1:-1].strip()
            continue
        if text.startswith("typing."):
            text = text[len("typing."):]
            continue
        if text.startswith("optional[") and text.endswith("]"):
            text, admits_none = text[len("optional["):-1].strip(), True
            continue
        members = (_top_level_split(text[len("union["):-1], ",")
                   if text.startswith("union[") and text.endswith("]")
                   else _top_level_split(text, "|"))
        if len(members) > 1:
            present = [m.strip() for m in members
                       if m.strip() not in ("none", "nonetype")]
            admits_none = admits_none or len(present) < len(members)
            if len(present) == 1:
                text = present[0]
                continue
            found: set = set()
            for member in present:
                held, none = _text_likeness(member)
                if held is None:
                    return None, admits_none
                found |= held
                admits_none = admits_none or none
            return (frozenset(found) or None), admits_none
        break
    one = _ANNOTATION_LIKENESS.get(annotation_kind(text) or "")
    return (frozenset({one}) if one else None), admits_none


def _members_likeness(members) -> "tuple[frozenset, bool]":
    """The likenesses of the members of a finite set, and whether it
    lists None or an absence; a missing value it lists has none."""
    from .domain import is_absent, is_missing
    found: set = set()
    lists_none = False
    for v in members:
        if is_absent(v):
            lists_none = True
        elif not is_missing(v):
            found.add(_given_likeness(v))
    return frozenset(found), lists_none


def _domain_likeness(bound) -> "tuple[frozenset, bool] | None":
    """Intent:
        The likenesses a declared domain holds, with whether it lists
        None or an absence: a space (`[0, 1]^3`, `R^n`) is a sequence;
        an interval and a named number set (`"Z"`, `"R"`, `⊂ Z`) are a
        number; a language is the likeness of its members
        (`_LANGUAGE_LIKENESS`, text for a string language); a finite
        set is the likenesses of its members; a union is each of its
        pieces'. A domain lists None when a finite set of it holds None
        or an absence, or when None is written as a member of the union
        (`[0, 1] | None`, `[0, 1] ∪ {null}`, `L[letters] | None`). None when the domain says nothing about likeness: no
        domain, or a `Domain` with no pieces and no stated type (only
        values removed, such as every missing value).
    """
    from . import _shapes
    from .conjecture import _BASE_TYPE_KIND, language_kind
    from .domain import Domain, LanguageRef, _is_enumerated, is_absent
    if bound is None:
        return None
    if _shapes.dims_of(bound):
        return frozenset({"sequence"}), False
    if isinstance(bound, str):
        kind = _BASE_TYPE_KIND.get(bound.strip())
        return (frozenset({_ANNOTATION_LIKENESS[kind]}), False) if kind else None
    if isinstance(bound, (set, frozenset)):
        return _members_likeness(bound)
    if isinstance(bound, tuple):
        return frozenset({"number"}), False
    if not isinstance(bound, Domain):
        return None
    number = _ANNOTATION_LIKENESS.get(_BASE_TYPE_KIND.get(bound.base_type, ""))
    if not bound.pieces:
        return (frozenset({number}), False) if bound.explicit_type and number \
            else None
    found: set = set()
    # a domain completed from a parameter's defaults (`policy` set)
    # takes its absence from them, a language's or a finite set's
    # absence staying as written
    written_absent = bound.absent and (bound.policy is None
                                       or bound.base_type == "L"
                                       or _is_enumerated(bound))
    lists_none = written_absent or any(is_absent(v) for v in bound.listed)
    for piece in bound.pieces:
        if isinstance(piece, LanguageRef):
            found.add(_LANGUAGE_LIKENESS.get(language_kind(piece), "other"))
        elif isinstance(piece, (set, frozenset)):
            held, listed = _members_likeness(piece)
            found |= held
            lists_none = lists_none or listed
        elif number is not None:
            found.add(number)
        else:
            found.add("other")
    return frozenset(found), lists_none


def _dimension_guarded(fn) -> frozenset:
    """The parameters whose shape an `enforce_dimensions` wrapper among
    `fn` and the functions it wraps (`__wrapped__`) guards."""
    found: set = set()
    for _ in range(16):
        if fn is None:
            break
        if _built_by_enforcement(fn):
            found |= set(getattr(fn, "__mathema_enforced_dimensions__", None) or {})
        try:
            fn = getattr(fn, "__wrapped__", None)
        except Exception:
            break
    return frozenset(found)


def _space_violation(name: str, value, bound) -> "str | None":
    """Intent:
        Why `value` is refused by a space whose every axis is fixed
        (`[0, 1]^3`, `[0, 1]^(2,3)`), as the text that follows the
        parameter's name (`=[1.0] has length 1; x takes a sequence of
        length 3`): a value of another shape (`_shapes.observed_shape`
        read against `_shapes.fits`), or a sequence with no shape (ragged
        rows). None when the shape fits, when the value is not a
        sequence (the likeness guard judges that), or when the space has
        an axis of free length (`R^n`, `R^(m,3)`).
    """
    from . import _shapes
    dims = _shapes.dims_of(bound)
    if not dims or any(_shapes.fixed_size(d) is None for d in dims):
        return None
    shape = _shapes.observed_shape(value)
    if shape == () or (shape is None and not _iterated(value)):
        return None
    if shape is not None and _shapes.fits(shape, dims):
        return None
    taken = (f"a sequence of {_shapes.expected(dims)}" if len(dims) == 1
             else f"a {_shapes.expected(dims)} matrix" if len(dims) == 2
             else f"an array of {_shapes.expected(dims)}")
    return f"={value!r} {_shapes.describe(shape)}; {name} takes {taken}"


def _given_likeness(value) -> str:
    """Intent:
        The likeness of one argument, a key of `_LIKENESS_WORDS`, or
        else a name for it: "absent" for None or an absence sentinel,
        "flag" for a Python or numpy bool, "number" for any number
        `domain.plain_number` reads (an int, a float, a complex, a
        Fraction, a Decimal, a numpy scalar), "text" for a string,
        "mapping", "sequence" (what `_iterated` reads as one, and an
        `AbstractVec`); a 0-d array is named as one ("a 0-d array"),
        and anything else by its type's name (`bytes`, `timedelta64`,
        `datetime64`, `MaskedConstant` for `np.ma.masked`). A numpy
        `timedelta64` or `datetime64` is no number, and a value whose
        conversion to a number raises is named by its type.
    """
    from collections.abc import Mapping
    from fractions import Fraction

    from .domain import is_absent, plain_number
    from .runtime_types import AbstractVec
    if is_absent(value):
        return "absent"
    if _dated(value):
        return type(value).__name__
    try:
        number = plain_number(value)
    except (TypeError, ValueError, OverflowError):
        return type(value).__name__
    if isinstance(number, bool):
        return "flag"
    if isinstance(number, (int, float, complex, Fraction)):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, Mapping):
        return "mapping"
    if _named_by_type(value):
        return type(value).__name__
    if getattr(value, "ndim", None) == 0 and hasattr(value, "shape"):
        return "a 0-d array"
    if isinstance(value, AbstractVec) or (
            not isinstance(value, (bytes, bytearray)) and _iterated(value)):
        return "sequence"
    return type(value).__name__


def _takes(likeness: frozenset, given: str) -> bool:
    """Whether a parameter taking `likeness` takes an argument of the
    likeness `given`, itself or through `_COERCIONS`."""
    return given in likeness or any((given, held) in _COERCIONS
                                    for held in likeness)


def _taken_words(likeness: frozenset, for_each: bool, classes: tuple = ()) -> str:
    """What a parameter takes, as a refusal names it: "a number",
    "a number or text", "a number or an instance of Unset", or
    `_FOR_EACH_WORDS` with each class after it ("a number, or numbers
    for each, or an instance of Unset")."""
    if for_each:
        return ", or ".join([_FOR_EACH_WORDS]
                            + [f"an instance of {c.__name__}" for c in classes])
    order = list(_LIKENESS_WORDS)
    return " or ".join([_LIKENESS_WORDS[held]
                        for held in sorted(likeness, key=order.index)]
                       + [f"an instance of {c.__name__}" for c in classes])


def _likeness_violation(name: str, value, held: tuple) -> "str | None":
    """Intent:
        Why `value` is refused by the parameter `name` whose guard
        `held` is a `_Held`, as the text
        that follows the parameter's name in the refusal
        (`=3 is a number; t takes text`), or None when it is let
        through: an argument of a likeness the parameter takes, itself
        or through `_COERCIONS`; an instance of a class of its union;
        None or an absence where it is admitted; a missing value (`_missing_marker`), which the
        domain judges as it does without the guard; and, for a
        for_each parameter, a collection (`_collection_elements`)
        whose every element is a number or a missing value, each
        missing element left to the domain in the same way. A None or
        absent element passes only where `element_none` holds (the
        annotation admits None or the domain lists it) and is then the
        null hole the domain judges; elsewhere its refusal names both
        ways to declare it. A for_each parameter given another iterable
        (a polars Series, a set, a generator) is refused with the
        collections it takes and the iterable's type
        (`_named_collection`), which it does not take element by element.
    """
    from .domain import is_absent
    likeness, admits_none, for_each, element_none, classes, written = held
    if is_absent(value):
        if admits_none:
            return None
    elif _missing_marker(value):
        return None
    if classes and isinstance(value, classes):
        return None
    given = _given_likeness(value)
    if _takes(likeness, given):
        return None
    elements = _collection_elements(value) if for_each else None
    if elements is not None:
        for i, element in enumerate(elements):
            if _missing_marker(element) or (element_none and is_absent(element)):
                continue
            each = _given_likeness(element)
            if not _takes(frozenset({"number"}), each):
                declare = (f". To take a None element, annotate {name}: "
                           f"{written or 'float'} | None or list null in "
                           f"{name}'s domain"
                           if is_absent(element) else "")
                return (f"={value!r} has element {i} ({element!r}), which is "
                        f"{_LIKENESS_WORDS.get(each, each)}; {name} takes "
                        f"{_FOR_EACH_WORDS}{declare}")
        return None
    taken = _taken_words(likeness, for_each, classes)
    if for_each and given == "sequence":
        # an iterable `_collection_elements` does not read element by
        # element: the refusal names the collections that are read
        taken = taken.replace(_FOR_EACH_WORDS,
                              f"{_FOR_EACH_WORDS} in {_FOR_EACH_TAKEN}", 1)
        taken += f", and {_named_collection(value)} is not taken element by element"
    return f"={value!r} is {_LIKENESS_WORDS.get(given, given)}; {name} takes {taken}"


def _named_collection(value) -> str:
    """A collection's type as a refusal names it, with its article and,
    outside the builtins, its package: "a set", "a generator",
    "a polars Series"."""
    kind = type(value)
    package = kind.__module__.split(".", 1)[0]
    named = kind.__name__ if package == "builtins" else f"{package} {kind.__name__}"
    return f"{'an' if named[0].lower() in 'aeiou' else 'a'} {named}"


def _written_hints(fn) -> dict:
    """`fn`'s annotations resolved as `typing.get_type_hints` resolves
    them where `fn` is defined, each as written: Python before 3.11
    reads `x: float = None` as `Optional[float]`, and here it stays
    `float`, the default of None read apart from the annotation."""
    import inspect
    import types
    written = types.SimpleNamespace(
        __annotations__=dict(getattr(fn, "__annotations__", None) or {}),
        __globals__=getattr(inspect.unwrap(fn), "__globals__", {}))
    return typing.get_type_hints(written)


def _parameter_likeness(fn, sig, merged_domain: dict, for_each,
                        written_domain: "dict | None" = None) -> dict:
    """Intent:
        `{param: _Held}` for each
        parameter of `fn` the likeness guard holds. The declared domain
        decides the likeness (`_domain_likeness`), then the annotation
        (`_annotation_likeness`); a parameter neither gives one is left
        out. A parameter whose annotation declares no likeness takes
        what its domain holds, None only where the domain lists it or,
        as a whole argument, where the default is None, and leaves the
        missing values to the domain's own rule. A numeric domain on a sequence
        parameter bounds its elements and leaves it a sequence. Where the
        domain holds no likeness the annotation declares, the domain
        decides and a `LikenessWarning` names the parameter. None is
        admitted by the annotation, a default of None, or a domain that
        lists it. A parameter whose domain holds "other" is left out.
        `for_each` (True, or names) marks number parameters that also
        take a collection of numbers. A parameter whose annotation alone
        fixes the likeness must have a default the guard takes
        (`_default_violation`), and so must one whose domain fixes it,
        the domain named as `_written_domain` gives it from
        `written_domain`, the bounds given to `enforce_domain`.

    Raises:
        DomainError: `for_each` names a parameter that is not a
            number parameter of `fn`, a parameter's default is of a
            likeness its annotation does not admit, or a class member
            of a parameter's union is a Protocol isinstance cannot
            check (`_unchecked_protocol`).
    """
    import inspect
    import warnings

    from ._annotation_text import annotation_text
    from .analysis import LikenessWarning
    try:
        hints = _written_hints(fn)
    except Exception:
        hints = {}
    out: dict = {}
    advice: dict = {}
    for p, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = hints.get(p, param.annotation)
        default = None if param.default is None else inspect.Parameter.empty
        stated, admits_none, classes = _annotation_likeness(annotation, default)
        _, declares_none, _ = _annotation_likeness(annotation, inspect.Parameter.empty)
        written = ("" if annotation is inspect.Parameter.empty
                   else annotation_text(annotation))
        bound = merged_domain.get(p)
        read = _domain_likeness(bound)
        lists_none = read is not None and read[1]
        if stated is None:
            # with no likeness from the annotation the domain alone fixes
            # it; None is admitted only where the domain lists it or the
            # default is None (a whole None, not an element), and
            # the missing values are left to the domain's own rule
            if read is None or not read[0] or "other" in read[0]:
                continue
            out[p] = _Held(read[0], admits_none or lists_none, False, lists_none,
                           (), written)
            advice[p] = ("domain", _written_domain(p, bound, written_domain))
            continue
        if read is None or not read[0]:
            likeness = stated
            advice[p] = ("annotation", annotation)
        elif "sequence" in stated and stated <= {"sequence", "number"} \
                and read[0] == {"number"}:
            likeness = stated
            advice[p] = ("annotation", annotation)
        else:
            likeness, listed = read
            admits_none = admits_none or listed
            advice[p] = ("domain", _written_domain(p, bound, written_domain))
            if not stated & likeness:
                warnings.warn(
                    f"enforce_domain(): {fn.__name__}()'s parameter {p} is "
                    f"annotated as {_taken_words(stated, False, classes)}, but "
                    f"its declared "
                    f"domain holds {_taken_words(likeness, False)}; the guard "
                    f"takes what the domain holds", LikenessWarning, stacklevel=3)
        if "other" in likeness:
            continue
        out[p] = _Held(likeness, admits_none, False, declares_none or lists_none,
                       classes, written)
    if for_each is not False and for_each is not None:
        _mark_for_each(fn, out, for_each)
    for p, held in out.items():
        problem = _unchecked_protocol(p, held)
        if problem is not None:
            raise DomainError(f"enforce_domain(): {fn.__name__}(): {problem}")
    for p, (by, held_by) in advice.items():
        if p not in out:
            continue
        problem = _default_violation(p, sig.parameters[p].default, by, held_by,
                                     out[p])
        if problem is not None:
            raise DomainError(f"enforce_domain(): {fn.__name__}(): {problem}")
    return out


def _unchecked_protocol(name: str, held: _Held) -> "str | None":
    """Why a class member of the union the parameter `name` is held to
    (`held.classes`) cannot be taken by isinstance, as a sentence naming
    the parameter, the member and the fix: a `typing.Protocol` not
    marked `@runtime_checkable`, for which isinstance raises
    `TypeError`. None when every member can be checked."""
    for member in held.classes:
        if getattr(member, "_is_protocol", False) \
                and not getattr(member, "_is_runtime_protocol", False):
            return (f"{name}'s union has the member {member.__name__}, "
                    f"a Protocol that isinstance cannot check. Mark "
                    f"{member.__name__} @runtime_checkable")
    return None


def _default_violation(name: str, default, by: str, held_by, held: tuple) -> "str | None":
    """Intent:
        Why the default of the parameter `name`, whose guard is `held`,
        is refused by likeness, as a sentence naming the default, its
        likeness and what the parameter takes, then the fix. Where the
        annotation alone fixes the likeness (`by` "annotation", `held_by`
        the annotation) the fix is the annotation widened by the
        default's type (`x's default 'auto' is text; x takes a number.
        Widen the annotation: x: float | str`); where the declared
        domain fixes it (`by` "domain", `held_by` the domain's text) the fix is
        the domain or the default (`x's default 'auto' is text; the
        domain [0.0, 1.0] takes a number. Add it to the domain or change
        the default`). None for no default, a default of None or an
        absence, a missing value, and a default the guard takes.
    """
    import inspect

    from .domain import is_absent
    if default is inspect.Parameter.empty or is_absent(default):
        return None
    if _likeness_violation(name, default, held) is None:
        return None
    given = _given_likeness(default)
    stated = f"{name}'s default {default!r} is {_LIKENESS_WORDS.get(given, given)}; "
    taken = _taken_words(held.likeness, held.for_each, held.classes)
    if by == "domain":
        return (f"{stated}the domain {held_by} takes {taken}. Add it to the "
                f"domain or change the default")
    return (f"{stated}{name} takes {taken}. Widen the annotation: "
            f"{name}: {_union_text(held_by)} | {type(default).__name__}")


def _union_text(annotation) -> str:
    """An annotation's text with a union written as its members joined
    by `|` (`float | str`, `float | None`), so a member added after it
    reads as one union; any other annotation as `annotation_text`
    gives it."""
    import types

    from ._annotation_text import annotation_text
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return " | ".join("None" if m is type(None) else _union_text(m)
                          for m in typing.get_args(annotation))
    return annotation_text(annotation)


def _written_domain(name: str, bound, written: "dict | None") -> str:
    """A parameter's declared domain as its author wrote it: the text
    given to `enforce_domain` for it, else the bound rendered plain and
    without its missing values by `domain.render_domain_bound` (`[0, 1]`
    for the bound `(0, 1)`; a claim's interval is stored as floats and
    reads `[0.0, 1.0]`)."""
    from .domain import render_domain_bound
    text = (written or {}).get(name)
    if isinstance(text, str):
        return text.strip()
    return render_domain_bound(bound)


def _mark_for_each(fn, out: dict, for_each) -> None:
    """Marks in `out` the number parameters `for_each` names (True names
    every one) as also taking a collection of numbers.

    Raises:
        DomainError: `for_each` names a parameter that is not a number
            parameter of `fn`.
    """
    numbers = [p for p, held in out.items() if held.likeness == {"number"}]
    named = numbers if for_each is True else list(
        (for_each,) if isinstance(for_each, str) else for_each)
    for p in named:
        if p not in numbers:
            raise DomainError(
                f"enforce_domain(): for_each names {p!r}, which is not a "
                f"number parameter of {fn.__name__!r}")
        out[p] = out[p]._replace(for_each=True)


def enforce_domain(domain: dict | None = None, key: str | None = None,
                   root: str = ".", *, enforce_likeness: bool = True,
                   for_each: "bool | tuple" = False):
    """Decorator: wrap a function so a call with an out-of-domain
    parameter value raises `ValueError` before the real function ever
    runs, instead of silently proceeding on data its own declared
    domain says it should not accept, the gap `domain_enforced[...]`
    (`mathema.check(fn, domain=..., strict=True)`) finds and reports,
    turned into an actual guard, with no change to the function body.

        @enforce_domain()   # picks up "for alpha in [0, 1], ..." automatically
        @claims_decorator("for alpha in [0, 1], f(x, alpha) <= max(x)")
        def ema(x: list, alpha: float) -> float:
            ...

        ema([1.0, 2.0], 1.5)   # raises ValueError: alpha=1.5 is outside [0, 1]

    The enforced domain is never a second, independently-typed copy of
    what a claim already states: every parameter interval declared on
    `fn`'s own claims (decorator, docstring, and a claims.yaml file too
    if `key`/`root` are given) is picked up automatically (see
    `_domain_from_declared_claims()`), merged with whatever
    `types.domain_from_signature()` infers from `Probability`/
    `Positive`/`Nonnegative` markers. An explicit `domain=` bound is
    only ever a convenience for a parameter with no declared-claim
    domain of its own; for one that already has one, it must match
    exactly, or this raises at decoration time rather than silently
    picking a value and letting the two drift apart. Every domain shape
    `check()` accepts is enforced here too: an `(lo, hi)` interval,
    `"Z"`/`"N"` (integer / non-negative integer), an explicit
    discrete set (a set, list or tuple of values, other than two numbers,
    which are an interval), a string in the domain grammar (`"(0, 1]"`,
    `"[-1, -0.5] ∪ [0.5, 3]"`), and a composite domain (`[0, 100] \\ {∅}`,
    `[0, 100] ⊂ Z`, a union), whether declared on a claim or passed
    explicitly. A parameter no source says
    anything about is left unchecked; this only ever narrows what a
    function accepts, never widens it, so composing it with the
    function's own existing guards (if any) is always safe.

    Each named parameter is also held to a likeness, a number, a flag
    (`bool`), text, a sequence or a mapping, before the body runs
    (`enforce_likeness=False` turns this off); `*args` and `**kwargs`
    are not checked. The declared domain
    decides it, with or without an annotation: an interval, a number
    set or an integer domain is a number, a space (`[0, 1]^3`) a sequence, a string
    language text, a finite set the
    likenesses of its members, so `{0.5, "auto"}` takes a number or
    text. Then the annotation's outer type: `list[float]` takes any
    sequence whatever its elements, and `int` takes any number; a union
    (`float | str`, `Union[float, str]`, inside `Optional` or written
    as a string) takes the likeness of each member, and an instance of
    each member that is a class of no likeness (`float | Unset`,
    `float | bytes`), a subclass included, with a domain as without
    one: the domain bounds the union's other members. Where
    the domain holds none of the likenesses the annotation declares, the domain
    decides and a `LikenessWarning` names the parameter; a numeric
    domain on a sequence parameter bounds its elements. A number
    parameter takes one number and refuses an array, a list or a
    Series, unless `for_each` names it (True names every number
    parameter): it then also takes a list, a tuple, an `AbstractVec`,
    a 0-d or 1-d array or a Series whose every element is a number,
    each element judged against the domain; a set, a generator, a
    range, a 2-D array or a DataFrame is refused. A bool is not a number, and a
    number is not a flag; a numpy `datetime64` or `timedelta64` other
    than NaT is neither.
    None and absence are refused unless the annotation is `Optional[X]`
    or `X | None`, the default is None, or the domain lists None, with
    no annotation as with one. A parameter with neither a domain nor an
    annotation of a guarded likeness (`Any`, `object`, `bytes`, a
    `Literal` or a class alone, or a union with `Any`, `object`, a
    `Literal`, or a class a string annotation names that cannot be
    resolved where the function is defined) is not checked, nor is one whose domain
    is a language of records. A missing value (a float, a complex, a
    Decimal or a numpy floating scalar holding nan, pandas NA, pandas
    NaT, a numpy `datetime64` or `timedelta64` holding NaT, a hole
    sentinel) passes the likeness guard whatever the likeness, `x: str`
    included, and is judged by the domain alone, which refuses it only
    where it excludes the missing values (`[0, 1] \\ {missing}`); so
    does a missing element of a for_each collection. A None element
    passes only where it is declared, by an annotation that admits None
    (`x: float | None`) or a domain that lists null (`[0, 1] ∪ {null}`),
    and is then the null hole the domain judges; a default of None does
    not declare it. Any other value is judged by its likeness,
    also one unequal to itself or an array holding nan. A refusal is a
    `DomainError` naming the parameter, the likeness given and the
    likeness it takes (`ema(): alpha='a' is text; alpha takes a
    number`). A value of
    another type is refused by its type, even one that converts to the
    likeness: a `pd.Timestamp`, or an object with `__float__`, passed
    for `x: float` (`f(): x=Timestamp('2026-01-01 00:00:00') is
    Timestamp; x takes a number`). Each parameter the guard holds gets
    an `excluded_outside_likeness(p)` claim, proven by construction,
    whose `mathema.likeness` meta lists the missing values it lets
    through (`exempt`) and, for a for_each parameter, the collections
    it takes (`each_of`), and each for_each parameter a `for_each(p)`
    claim, which the probe decides; a for_each parameter's
    `excluded_outside_domain(p)` claim says each element outside the
    domain is refused.

    Raises:
        DomainError: at decoration, `for_each` names a parameter that
            is not a number parameter, or a parameter has a default of a
            likeness it does not take: where the annotation alone fixes
            the likeness the refusal names the widened annotation
            (`f(x: float = 'auto')`: `f(): x's default 'auto' is text;
            x takes a number. Widen the annotation: x: float | str`),
            and where the declared domain fixes it the domain, as
            given to `enforce_domain` or else rendered plain (`x's
            default 'auto' is text; the domain [0, 1] takes a number.
            Add it to the domain or change the default`)."""
    def decorator(fn):
        import functools

        from .domain import is_absent, number_member
        from .grammar import is_missing, domain_contains, render_domain
        from .types import domain_from_signature

        declared_domain = _domain_from_declared_claims(fn, key, root)
        explicit = {p: _explicit_bound(bounds)
                    for p, bounds in (domain or {}).items()}
        for p, given in explicit.items():
            if p in declared_domain and declared_domain[p] != given:
                raise DomainError(
                    f"enforce_domain(): explicit domain for {p!r} {given} "
                    f"conflicts with the declared claim domain "
                    f"{declared_domain[p]} on {fn.__name__!r}; these must "
                    "not diverge")
        merged_domain = {**_domain_from_entry_asserts(fn),
                         **domain_from_signature(fn, guards=False),
                         **declared_domain, **explicit}
        sig = callable_signature(fn)
        # a shape an inner enforce_dimensions wrapper already guards is
        # left to it, so the refusal reads the same in either order
        shaped_inside = _dimension_guarded(fn)
        guarded_likeness = (_parameter_likeness(fn, sig, merged_domain, for_each,
                                                domain)
                            if enforce_likeness else {})

        def _check_scalar(value, bounds, slot: bool = False) -> bool:
            """`True` when `value` is a candidate this `bounds` shape
            could ever be violated by, an `Interval`/`"Z"`/`"N"`/a
            `Domain` with no discrete-set piece can only ever be
            satisfied or violated by a number, so a non-numeric value
            (a string, say) was always silently exempt rather than
            flagged, and stays that way; a discrete-set-shaped bound
            (a bare `frozenset`, or a `Domain` with at least one) has
            no such restriction, `domain_contains()` itself already
            knows how to test membership for any hashable value.
            Missingness is checked *before* any of that, unconditionally;
            it's an orthogonal axis from "is this bound shape
            numeric", not a special case of "not a number", so the
            numeric-only exemption above must never also silently
            exempt a missing value from a domain that explicitly
            excludes it. A number is missing only by the value it
            holds (`_missing_marker`), so a float subclass holding 5.0
            whose `!=` always answers True is the number 5.0."""
            if isinstance(bounds, frozenset):
                try:
                    if value in bounds:
                        return True     # a listed member, None included
                except TypeError:
                    pass
                if is_absent(value) and any(is_absent(m) for m in bounds):
                    return True     # None where the set lists null
            if is_absent(value) or _missing_marker(value):
                return domain_contains(value, bounds, slot=slot)
            if getattr(bounds, "base_type", None) == "L":
                # a language domain judges every value, a string first
                # of all; nothing is exempt from it
                return domain_contains(value, bounds)
            numeric_only = (isinstance(bounds, (str, tuple))
                            or (hasattr(bounds, "pieces")
                                and not any(isinstance(p, frozenset) for p in bounds.pieces)))
            # a number of any numeric type (a bool, a numpy scalar, a
            # Fraction, a Decimal, a complex) is judged by its value;
            # a zero-imaginary complex reads as the real number it is
            member = number_member(value, bounds)
            if member is not None:
                return member
            if is_missing(value):
                # not a number, but unequal to itself or named like a
                # missing-value type: judged as a missing value
                return domain_contains(value, bounds, slot=slot)
            if numeric_only:
                return True   # not a number: not a candidate, exempt
            return domain_contains(value, bounds)

        def _violation(name: str, value) -> str | None:
            held = guarded_likeness.get(name)
            if held is not None:
                problem = _likeness_violation(name, value, held)
                if problem is not None:
                    return problem
                if held.classes and isinstance(value, held.classes):
                    # an instance of a class of the union: the domain
                    # bounds the union's other members
                    return None
            bounds = merged_domain.get(name)
            if bounds is None:
                return None
            if getattr(bounds, "base_type", None) == "L":
                # a language judges the argument as one value, even one
                # that iterates (a model over its fields, a list over its
                # items), and its own explanation says why it refused
                if _check_scalar(value, bounds):
                    return None
                from .claim_families import _why_outside, _witness_value
                return (f"={_witness_value(value)} outside its declared domain "
                        f"{render_domain(bounds, show_missing=True)}"
                        f"{_why_outside(value, bounds)}")
            shaped = (None if name in shaped_inside
                      else _space_violation(name, value, bounds))
            if shaped is not None:
                return shaped
            # A sequence-valued argument (list/tuple/array/Series, any
            # real iterable that isn't itself a string/bytes/mapping) is
            # checked element by element against the same domain a
            # scalar parameter of that name would be, previously
            # unconditionally skipped ("not a numeric value") for every
            # non-numeric value, so a list/array-typed parameter had no
            # domain enforcement at all, missing values or otherwise.
            # `domain_contains()` itself decides whether a
            # missing element is exempt (allowed unless the domain
            # explicitly excludes it); this loop doesn't special-case
            # missingness at all, it's just one more value to check.
            if _table(value):
                return (f"={value!r} is a table; {name}'s domain judges a "
                        f"collection element by element, and a table is "
                        f"not read as one")
            elements = (_collection_elements(value) if held is not None and held.for_each
                        else list(value) if _iterated(value) else None)
            if elements is not None:
                for i, el in enumerate(elements):
                    if not _check_scalar(el, bounds, slot=True):
                        return (f"={value!r} has element {i} ({el!r}) outside its declared "
                                f"domain {render_domain(bounds, show_missing=True)}")
                return None
            if not _check_scalar(value, bounds):
                return f"={value!r} outside its declared domain {render_domain(bounds, show_missing=True)}"
            return None

        policies = _policies_from_declared_claims(fn, key, root)

        def _check(args, kwargs):
            """The arguments bound to `fn`'s parameters, raising
            `DomainError` at the first outside its domain."""
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            for name, value in bound.arguments.items():
                if name not in merged_domain and name not in guarded_likeness:
                    continue
                problem = _violation(name, value)
                if problem is not None:
                    raise DomainError(f"{fn.__name__}(): {name}{problem}")
            return bound

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = _check(args, kwargs)
            if policies:
                # a policy that says f raises on a missing or absent input
                # rejects it here; drops and propagates are checked on the
                # result
                arguments = dict(bound.arguments)
                refused = _policy_guard(fn, policies, arguments)
                if refused is not None:
                    raise refused
                out = fn(*args, **kwargs)
                broken = _policy_exit(policies, arguments, out)
                if broken is not None:
                    raise MissingValueError(f"{fn.__name__}(): {broken}")
                return out
            return fn(*args, **kwargs)

        wrapper.__mathema_enforced_domain__ = merged_domain
        wrapper.__mathema_enforced_likeness__ = {
            p: (held.likeness, held.for_each, held.classes)
            for p, held in guarded_likeness.items()}
        _ENFORCING_WRAPPERS.add(wrapper)
        if not policies:
            # the check the wrapper makes before calling `fn`, which then
            # returns as it is
            wrapper.__mathema_domain_check__ = _check
        _declare_exclusions(wrapper, fn, sorted(merged_domain), "enforce_domain")
        _declare_likeness(wrapper, fn, guarded_likeness)
        return wrapper
    return decorator


_RANGE_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
              ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
_FLIPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _constant(text: str) -> "float | None":
    """A claim side as a number, or None when it is not a constant."""
    import ast
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        try:
            value = ast.literal_eval(text.strip().replace("^", "**"))
        except (ValueError, SyntaxError):
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _range_from_claims(fn, key: "str | None", root: str) -> list:
    """Intent:
        The `(relation, bound)` checks the function's own declared claims
        state on its result: every link `f(<its parameters>) <rel>
        <number>` (or the number on the left), chained links included,
        each read as the result compared with the number.
    """
    from .conjecture import claim as _parse
    from .grammar import normalize
    entries = declared_from_function(fn)
    if key is not None:
        from .spec import load_declared, merge_entries
        file_entry = load_declared(root).get(key, {}).get("entry", {})
        entries = merge_entries({"claims": entries}, file_entry)["claims"]
    params = list(callable_signature(fn).parameters)
    call = normalize(f"f({', '.join(params)})").replace(" ", "")
    out: list = []
    for c in entries:
        text = c.get("statement") or c.get("law") or ""
        try:
            cj = _parse(text)
        except Exception:
            continue
        if cj.assuming:
            continue
        for lhs, rel, rhs in (cj.links or [(cj.lhs, cj.relation, cj.rhs)]):
            if rel not in _RANGE_OPS:
                continue
            left, right = (lhs or "").replace(" ", ""), (rhs or "").replace(" ", "")
            if left == call and _constant(rhs or "") is not None:
                out.append((rel, _constant(rhs)))
            elif right == call and _constant(lhs or "") is not None:
                out.append((_FLIPPED[rel], _constant(lhs)))
    return out


def _range_from_exit_asserts(fn) -> "tuple[list, set]":
    """Intent:
        `(checks, lines)`: the `(relation, bound)` checks the asserts
        just before the body's final `return <name>` state on that name,
        and the source lines those asserts sit on. None for a callable
        standing for a function another frontend read
        (`analysis.foreign_body`), whose Python source is a wrapper's.
    """
    import ast
    import inspect
    import textwrap

    from .analysis import foreign_body
    if foreign_body(fn):
        return [], set()
    try:
        lines, start = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return [], set()
    func = next((n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None)
    if func is None or not func.body:
        return [], set()
    last = func.body[-1]
    if not (isinstance(last, ast.Return) and isinstance(last.value, ast.Name)):
        return [], set()
    name = last.value.id
    ops = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
    checks: list = []
    where: set = set()
    for stmt in reversed(func.body[:-1]):
        if not isinstance(stmt, ast.Assert):
            break
        test = stmt.test
        if not isinstance(test, ast.Compare):
            continue
        operands = [test.left, *test.comparators]
        found: list = []
        for left, op, right in zip(operands, test.ops, operands[1:]):
            rel = ops.get(type(op))
            if rel is None:
                found = []
                break
            if isinstance(left, ast.Name) and left.id == name:
                bound = _constant(ast.unparse(right))
                if bound is not None:
                    found.append((rel, bound))
            elif isinstance(right, ast.Name) and right.id == name:
                bound = _constant(ast.unparse(left))
                if bound is not None:
                    found.append((_FLIPPED[rel], bound))
        if found:
            checks.extend(found)
            where.add(stmt.lineno + start - 1)
    return checks, where


def _result_interval(marker):
    """The range a bound marker states for a value, as an `Interval`
    with infinite ends where the marker states none (`Positive` is
    `(0, oo)`), or None for a marker that states no range."""
    import math

    from .domain import Interval
    from .types import (InRange, Negative, Nonnegative, Nonpositive,
                        Positive, Probability, UnitBall, UnitInterval)
    if isinstance(marker, InRange):
        closed_lo, closed_hi = marker.closed
        return Interval(float(marker.lo), float(marker.hi), closed_lo,
                        closed_hi)
    ranges = {Probability: Interval(0.0, 1.0),
              UnitInterval: Interval(0.0, 1.0),
              UnitBall: Interval(-1.0, 1.0),
              Positive: Interval(0.0, math.inf, False, False),
              Nonnegative: Interval(0.0, math.inf, True, False),
              Negative: Interval(-math.inf, 0.0, False, False),
              Nonpositive: Interval(-math.inf, 0.0, False, True)}
    return ranges.get(type(marker))


def enforce_range(key: "str | None" = None, root: str = "."):
    """Decorator: wrap a function so a result outside its declared range
    raises `RangeError` after the body runs, instead of handing the
    caller a value the function says it never returns.

        @enforce_range()
        def odds(x: float) -> Annotated[float, Probability]:
            return x / 2

        odds(3.0)   # RangeError: odds(): the result 1.5 is outside [0, 1]

    The range is read from what the function already states: a bound
    marker on the return annotation (`Probability`, `Positive`,
    `InRange(...)`), every `f(<its parameters>) <rel> <number>` its own
    claims declare (decorator, docstring, and a claims.yaml file when
    `key`/`root` are given), and the asserts just before a final
    `return <name>` that compare that name with a number. An exit assert
    the body raises is reported as the RangeError it states ("range
    violation caught"), so the range holds whether or not Python strips
    asserts. A result that is not a number is not judged."""
    def decorator(fn):
        import functools
        import numbers

        from .grammar import render_domain
        from .types import _hints, _markers

        intervals = [b for m in _markers(_hints(fn).get("return"))
                     if (b := _result_interval(m)) is not None]
        checks = _range_from_claims(fn, key, root)
        assert_checks, assert_lines = _range_from_exit_asserts(fn)
        checks = checks + assert_checks

        def outside(value) -> "str | None":
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                return None
            for bound in intervals:
                lo, hi = bound[0], bound[1]
                below = value < lo or (value == lo and not bound.closed_lo)
                above = value > hi or (value == hi and not bound.closed_hi)
                if below or above:
                    return f"outside {render_domain(bound)}"
            for rel, number in checks:
                if not _RANGE_OPS[rel](value, number):
                    return f"not {rel} {number:g}"
            return None

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                out = fn(*args, **kwargs)
            except AssertionError as exc:
                tb = exc.__traceback__
                while tb is not None and tb.tb_next is not None:
                    tb = tb.tb_next
                if tb is not None and tb.tb_lineno in assert_lines \
                        and tb.tb_frame.f_code is getattr(fn, "__code__", None):
                    raise RangeError(
                        f"{fn.__name__}(): range violation caught by the "
                        f"exit assert on its result") from exc
                raise
            problem = outside(out)
            if problem is not None:
                raise RangeError(f"{fn.__name__}(): the result {out!r} is "
                                 f"{problem}, range violation caught")
            return out

        wrapper.__mathema_enforced_range__ = {
            "intervals": intervals, "checks": checks}
        return wrapper
    return decorator


def _domain_from_entry_asserts(fn) -> dict:
    """Intent:
        `{param: Interval}` from the asserts at the top of fn's body
        that compare a parameter with numbers (`assert 0 <= x <= 1`,
        `assert x > 0`), read before any other statement, so
        `enforce_domain` turns each into the guard it states.
    """
    import ast
    import inspect
    import math
    import textwrap

    from .analysis import foreign_body
    from .domain import Interval
    if foreign_body(fn):
        return {}
    try:
        lines, _start = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return {}
    func = next((n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None)
    if func is None:
        return {}
    params = {a.arg for a in func.args.args + func.args.kwonlyargs}
    ops = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
    ends: dict = {}
    body = func.body
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    for stmt in body:
        if not isinstance(stmt, ast.Assert):
            break
        test = stmt.test
        if not isinstance(test, ast.Compare):
            continue
        operands = [test.left, *test.comparators]
        for left, op, right in zip(operands, test.ops, operands[1:]):
            rel = ops.get(type(op))
            if rel is None:
                continue
            if isinstance(left, ast.Name) and left.id in params:
                name, bound = left.id, _constant(ast.unparse(right))
            elif isinstance(right, ast.Name) and right.id in params:
                name, bound = right.id, _constant(ast.unparse(left))
                rel = _FLIPPED[rel]
            else:
                continue
            if bound is None:
                continue
            lo, hi, closed_lo, closed_hi = ends.get(
                name, (-math.inf, math.inf, False, False))
            if rel in (">", ">=") and bound >= lo:
                lo, closed_lo = bound, rel == ">="
            elif rel in ("<", "<=") and bound <= hi:
                hi, closed_hi = bound, rel == "<="
            ends[name] = (lo, hi, closed_lo, closed_hi)
    return {name: Interval(lo, hi, closed_lo, closed_hi)
            for name, (lo, hi, closed_lo, closed_hi) in ends.items()}


def _declare_exclusions(wrapper, fn, params, ref_surface: str) -> None:
    """The decorator that MAKES out-of-domain rejection true also
    DECLARES it: one `excluded_outside_domain(p)` claim per guarded
    parameter joins the decorator claims surface, so `check()`
    adjudicates the enforcement like any other declared claim (proven
    structurally, rejection by construction). Claims are merged by
    name, so a parameter two guards cover is one row, whichever is
    applied first."""
    auto_declared = []
    for p in params:
        d = _declare(_claim(f"excluded_outside_domain({p})"))
        d["authored"] = _authored_entry(fn, "decorator",
                                        ref_surface=ref_surface)
        auto_declared.append(d)
    existing = list(getattr(wrapper, "__mathema_claims__", []) or [])
    by_name = {c.get("name"): c for c in existing}
    by_name.update({c.get("name"): c for c in auto_declared})
    wrapper.__mathema_claims__ = list(by_name.values())


def _declare_likeness(wrapper, fn, guarded: dict) -> None:
    """One `excluded_outside_likeness(p)` claim per parameter whose
    likeness the `enforce_domain` wrapper checks, and one
    `for_each(p)` claim per parameter it takes as for_each,
    joined to the decorator claims surface beside
    `excluded_outside_domain`, so `check()` adjudicates the likeness
    guard as a declared claim, proven by construction, and the
    for_each declaration as one the probe decides."""
    texts = [f"excluded_outside_likeness({p})" for p in sorted(guarded)]
    texts += [f"for_each({p})" for p, held in sorted(guarded.items())
              if held.for_each]
    if not texts:
        return
    auto_declared = []
    for text in texts:
        d = _declare(_claim(text))
        d["authored"] = _authored_entry(fn, "decorator",
                                        ref_surface="enforce_domain")
        auto_declared.append(d)
    existing = list(getattr(wrapper, "__mathema_claims__", []) or [])
    by_name = {c.get("name"): c for c in existing}
    by_name.update({c.get("name"): c for c in auto_declared})
    wrapper.__mathema_claims__ = list(by_name.values())


def enforce_dimensions(key: str | None = None, root: str = "."):
    """Decorator: wrap a function so a call whose arguments have the
    wrong dimensions raises `ValueError` before the real function runs,
    and a result of the wrong dimensions raises after it. The shape
    analogue of `@enforce_domain`, which guards a parameter's value
    domain and knows nothing about shapes; the two stack:

        @enforce_dimensions()
        @enforce_domain()
        def matvec(a: Mat("m", "n"), x: Vec("n")) -> Vec("m"):
            ...

        matvec([[1, 2, 3, 4]] * 3, [1, 1, 1, 1, 1])
        # ValueError: matvec: x has length 5; a is 3 by 4, so x must have length 4

    At entry, every shaped parameter (a `Shape`, `Vec` or `Mat` marker,
    or a space a claim's own binding states, `for A in R^(30,15)`) has
    the rank and the fixed sizes its dimensions state, and a dimension
    name shared across parameters agrees across the actual arguments; a
    runtime type reports its shape the way its adapter reads it, and a
    table of equal columns against two dimensions is its rows by its
    columns. A space a claim binds also states its entries: every entry
    of `R^(30,15)` is a real number (an imaginary entry, an infinity,
    text or a bool is outside), every entry of `[0, 1]^30` lies in
    `[0, 1]`, and a missing entry follows the space's own missing rule.
    A marker alone states a shape and nothing about the entries. At
    exit, the result matches the return marker with the names this call
    bound (`Vec("m")` after `a` was 3 by 4 means length 3). Each
    failure names the parameter (or the result), the shape found and
    the shape expected. Like `@enforce_domain`, the decorator declares
    what it makes true: one `excluded_outside_domain(p)` claim per
    guarded parameter, proven by construction.

    Every rejection is a `DimensionError`, a `ValueError`; its `at_exit`
    says whether the result, rather than an argument, broke the shape.

    A declared dimension premise is enforced too:

        @enforce_dimensions()
        @claims_decorator("assuming len(x) == len(y), f(x, y) == f(y, x)")
        def dot(x: list, y: list) -> float:
            return sum(a * b for a, b in zip(x, y))

        dot([1.0, 2.0], [3.0])   # raises ValueError: dim(x, 0)=2 != dim(y, 0)=1

    Every `assuming dim(<arg>, <axis>) <rel> dim(<arg>, <axis>)` and
    `... <rel> <const>` premise on the function's own claims (decorator,
    docstring, and a claims.yaml file when `key`/`root` are given) is
    enforced. `dim(x, 0)` reads the outer length; a higher axis reads
    into nested sequences and raises the same honest `IndexError` an
    over-indexed axis always does. A premise mentioning anything but a
    plain argument dimension against another or a constant is left to
    adjudication, never guessed at runtime. Purely narrowing: a call
    the premises admit reaches the real function unchanged.

    This never makes a claim true by fiat, exactly as `@enforce_domain`
    does not: it makes the function REJECT inputs the claim was never
    about, so `assuming <premise>, <law>` and a guard for `<premise>`
    are the same precondition stated once."""
    import ast
    import dataclasses
    import functools

    from .conjecture import _parse_assuming_links, _split_top_and
    from .grammar import extract_assuming_clause, normalize

    def _premises(fn) -> list:
        entries = declared_from_function(fn)
        if key is not None:
            from .spec import load_declared, merge_entries
            file_entry = load_declared(root).get(key, {}).get("entry", {})
            entries = merge_entries({"claims": declared_from_function(fn)},
                                    file_entry)["claims"]
        out: list = []
        for c in entries:
            statement = c.get("statement") or c.get("law") or ""
            clause, _ = extract_assuming_clause(normalize(statement))
            if not clause:
                continue
            body = clause[len("assuming "):] if clause.startswith(
                "assuming ") else clause
            for part in _split_top_and(body):
                for link in _parse_assuming_links(part) or ():
                    out.append((link.lhs, link.relation, link.rhs))
        return out

    def _dim_ref(text):
        try:
            node = ast.parse(text, mode="eval").body
        except SyntaxError:
            return None
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "dim" and len(node.args) == 2
                and isinstance(node.args[0], ast.Name)
                and isinstance(node.args[1], ast.Constant)):
            return (node.args[0].id, int(node.args[1].value))
        return None

    def _const(text):
        try:
            v = ast.literal_eval(text)
            return v if isinstance(v, (int, float)) else None
        except Exception:
            return None

    def _measure(value, axis):
        v = value
        for _ in range(axis):
            v = v[0]
        return len(v)

    _OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
            ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b, "<": lambda a, b: a < b}

    def decorator(fn):
        premises = _premises(fn)
        sig = callable_signature(fn)
        from . import _shapes
        from .types import shapes_from_signature
        try:
            plan = _shapes.dimension_plan(
                shapes_from_signature(fn),
                _domain_from_declared_claims(fn, key, root))
        except ValueError as e:
            raise DomainError(f"enforce_dimensions(): {e}") from e
        # an enforce_domain guard already on fn judges every number of a
        # parameter it covers, in its own words, so stacking the two in
        # either order reports a number outside the domain the same way
        covered = set(getattr(fn, "__mathema_enforced_domain__", None) or ())
        plan = dataclasses.replace(
            plan, numbers_judged_elsewhere=frozenset(
                covered & set(plan.elements)))

        def entry(args, kwargs):
            # the dimensions of the arguments: raises where they disagree
            # with the markers or a declared premise, else the names the
            # call bound
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            av = bound.arguments
            problem, bound_names = _shapes.entry_problem(plan, av)
            if problem is not None:
                raise DimensionError(f"{fn.__name__}: {problem}")
            for lhs, rel, rhs in premises:
                left = _dim_ref(lhs)
                if left is None or left[0] not in av:
                    continue
                lval = _measure(av[left[0]], left[1])
                right = _dim_ref(rhs)
                if right is not None and right[0] in av:
                    rval = _measure(av[right[0]], right[1])
                    rdesc = f"dim({right[0]}, {right[1]})={rval}"
                else:
                    rval = _const(rhs)
                    if rval is None:
                        continue
                    rdesc = str(rval)
                if not _OPS[rel](lval, rval):
                    raise ValueError(
                        f"{fn.__name__}: dim({left[0]}, {left[1]})={lval} "
                        f"violates the declared premise "
                        f"dim({left[0]}, {left[1]}) {rel} {rdesc}")
            return bound_names

        def leave(bound_names, result):
            # the dimensions of the result: raises where they disagree
            # with the return marker
            problem = _shapes.exit_problem(plan, bound_names, result,
                                           fn.__name__)
            if problem is not None:
                raise DimensionError(problem, at_exit=True)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound_names = entry(args, kwargs)
            result = fn(*args, **kwargs)
            leave(bound_names, result)
            return result

        # what the guard checks, read back by every sampler as the
        # parameter's declared shape, so the engine's own draws are
        # never the draws the guard rejects
        wrapper.__mathema_enforced_dimensions__ = {
            p: dims for p, (dims, _source) in plan.params.items()}
        _ENFORCING_WRAPPERS.add(wrapper)
        # the checks the wrapper makes before and after calling `fn`
        wrapper.__mathema_dimension_check__ = (entry, leave)
        _declare_exclusions(wrapper, fn, sorted(plan.params),
                            "enforce_dimensions")
        return wrapper

    return decorator


def enforce_structure(key: str | None = None, root: str = "."):
    """Decorator: wrap a function so a call whose matrix argument lacks
    a declared STRUCTURE raises `ValueError` before the real function
    runs. The structure analogue of `@enforce_domain` (value domains)
    and `@enforce_dimensions` (shape relations): here the guard is a
    matrix property (symmetric, positive-definite, finite, ...).

        @enforce_structure()
        def solve(a: Mat("n", "n", PositiveDefinite), b: Vec("n")):
            ...

        solve([[1, 2], [3, 4]], [1, 2])   # ValueError: a is not
                                          # is_positive_definite

    Every structure declared on a parameter is enforced: a signature
    marker (`Mat(..., Symmetric)`) and a `is_<prop>(param)` claim on
    the function (decorator, docstring, and a claims.yaml file when
    `key`/`root` are given), entailment-closed, so a
    `PositiveDefinite` marker also enforces symmetry. A property the
    registry cannot decide for an argument (a spectral check with no
    numpy) is skipped rather than raising, never a false rejection.
    `Finite` and `Real` are the exception: an argument that is not a
    number, nor a vector or matrix of numbers (None, a string, a list
    holding None), does not have the declared structure and raises,
    with or without numpy.

    Like `@enforce_domain`, it makes the function REJECT inputs the
    claim was never about and auto-declares the matching
    `is_<prop>(param)` claim, so `is_<prop>(A)` as a precondition and
    the runtime guard are the same statement made once."""
    import functools

    from . import matrices as _mtx
    from .grammar import parse_domain_safety, normalize

    def _declared(fn) -> dict:
        """{param: entailed props} from signature markers and declared
        is_<prop>(param) claims."""
        from .types import structures_from_signature
        out = {p: set(props)
               for p, props in structures_from_signature(fn).items()}
        entries = declared_from_function(fn)
        if key is not None:
            from .spec import load_declared, merge_entries
            file_entry = load_declared(root).get(key, {}).get("entry", {})
            entries = merge_entries({"claims": declared_from_function(fn)},
                                    file_entry)["claims"]
        for c in entries:
            parsed = parse_domain_safety(
                normalize(c.get("statement") or c.get("law") or ""))
            if (parsed is not None and not parsed[0].startswith("not ")
                    and parsed[0] in _mtx.PROPERTIES
                    and parsed[1].isidentifier()):
                out.setdefault(parsed[1], set()).add(parsed[0])
        return {p: _mtx.entailed(props) for p, props in out.items() if props}

    def decorator(fn):
        declared = _declared(fn)
        sig = callable_signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            for param, props in declared.items():
                if param not in bound.arguments:
                    continue
                value = bound.arguments[param]
                for prop in sorted(props):
                    got = _mtx.PROPERTIES[prop].check(value)
                    numberless = (got is None
                                  and _mtx.PROPERTIES[prop].level == "finite"
                                  and not _mtx.is_numeric(value))
                    if got is False or numberless:
                        raise ValueError(
                            f"{fn.__name__}: {param} is not "
                            f"{prop} ({prop[3:].replace('_', ' ')})"
                            + (", the value is not a number"
                               if numberless else ""))
            return fn(*args, **kwargs)

        # auto-declare the matching predicate claims, as enforce_domain
        # declares excluded_outside_domain, so the guard and the claim
        # are one statement
        auto = []
        for param, props in declared.items():
            for prop in sorted(props):
                d = _declare(_claim(f"{prop}({param})"))
                d["authored"] = _authored_entry(
                    fn, "decorator", ref_surface="enforce_structure")
                auto.append(d)
        existing = list(getattr(wrapper, "__mathema_claims__", []) or [])
        by_name = {c.get("name"): c for c in existing}
        by_name.update({c.get("name"): c for c in auto})
        wrapper.__mathema_claims__ = list(by_name.values())
        return wrapper

    return decorator

