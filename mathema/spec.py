# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The decoupled spec: everything mathema knows about a function, as a
standalone YAML record conforming to the claim-driven-development repo's
v0.2.0/record-schema.md; intent, identity, claims with verdicts, references,
and the chain of reasoning that connects them. The `math` and `concepts`
fields are reserved for a future understanding/Mathemata layer and are
always empty in a v0.1 record.

The spec is deliberately independent of the Python implementation: it carries
the identity hashes, so it can outlive the code and be re-verified against a
regeneration.
"""
from __future__ import annotations

import datetime
import functools
import os
import re
import sys
import unicodedata

from . import _run_scope
from ._float_text import exact_float_text
from .records import (SUPPORTED_VERDICTS, classify_verdict,
                      pseudo_infinity_range, statement_text)
from .routes import examine_predicates, is_proof_route

# The CDD spec version this module's writer/reader conforms to: see the
# sibling claim-driven-development repo's v0.2.0/record-schema.md and
# CHANGELOG.md. Stamped into every record's lineage.CDD_spec_version field.
SPEC_VERSION = "0.3.0"



def reasoning_chain(ex) -> list[dict]:
    """The persistent chain of reasoning: intent → structure → formalization →
    derivation → evidence → situation in the concept graph. Each link states
    its claim and its basis (which evidence class it rests on)."""
    chain: list[dict] = []
    f = ex.facts
    if f.doc_intent:
        chain.append({"step": "intent", "claim": f.doc_intent,
                      "basis": "documented; the author's stated purpose"})
    for loop in f.loops:
        if loop.kind == "fold":
            chain.append({"step": "structure",
                          "claim": f"a left fold over {loop.iter_src} with accumulator '{loop.acc}'",
                          "basis": "read off the AST"})
    if f.comprehensions:
        chain.append({"step": "structure",
                      "claim": f"comprehension pipeline: {', '.join(f.comprehensions)}",
                      "basis": "read off the AST"})
    if ex.lifted is not None:
        chain.append({"step": "formalization", "claim": ex.lifted.unicode,
                      "basis": "symbolic lift of the body"})
        for d in ex.lifted.derived:
            link = {"step": "derivation", "claim": d.statement,
                    "basis": d.sketch or "symbolic derivation"}
            if d.condition:
                link["condition"] = d.condition
            chain.append(link)
    for p in ex.probes:
        if p.verdict == "proven":
            # a proven conjecture (check_conjectures()'s derive route,
            # not ex.lifted.derived's automatic-derivation pass above;
            # the two are different sources of a "derivation" step) has
            # no `n` and no counterexample; its own sketch *is* the
            # basis, the algebraic derivation that settled it.
            chain.append({"step": "derivation", "claim": p.statement,
                          "basis": p.sketch or "symbolic derivation"})
        elif p.verdict == "holds":
            chain.append({"step": "evidence", "claim": p.statement,
                          "basis": f"probed, n={p.n}"})
        elif p.verdict == "falsified":
            # a derive-route disproof carries its reasoning in `sketch`,
            # not `counterexample` (there's no single sampled input to
            # name, the two sides simplify to different expressions
            # over the whole domain); a probe-route falsification is the
            # reverse. Prefer whichever one the verdict actually has.
            basis = (f"counterexample {p.counterexample}" if p.counterexample
                    else p.sketch or "falsified")
            chain.append({"step": "refutation", "claim": f"NOT ({p.statement})",
                          "basis": basis})
        elif classify_verdict(p.verdict) in ("skipped", "unknown"):
            chain.append({"step": "gap", "claim": p.statement,
                          "basis": p.sketch or p.note or "could not be checked"})
    if ex.concepts:
        chain.append({"step": "situating",
                      "claim": "instantiates: " + ", ".join(t.name for t in ex.concepts),
                      "basis": "deterministic concept tagging"})
    return chain


def group_references(triples) -> dict:
    """Intent:
        The record's references section, nested by role: plain
        citations under `reference`, working links under their own
        roles (`analysis`, `evidence`, `policy`). Only roles that
        actually have links appear; the item shape stays
        `{title, url}`.
    """
    grouped: dict = {}
    for t, u, via in triples or []:
        grouped.setdefault(via or "reference", []).append(
            {"title": t, "url": u})
    return grouped


# the record's authored.surface speaks the record schema's well-known
# surface names; row_source's internal tokens translate here, at the one
# write site, so nothing else in the pipeline changes vocabulary
_AUTHORED_SURFACES = {"declared": "claims-file", "types": "annotation",
                      "ad_hoc": "inline"}


def authored_block(meta: dict | None, note: str = "") -> dict:
    """A verified claim row's `authored` object. `surface` is stamped
    from what the pipeline observed (`records.row_source`); every other
    key is carried from the claim's own declared `authored` statement
    (threaded through meta as `mathema.authored`), the author's word on
    who/when/where, which this tool never overwrites. A v0.1.0-era bare
    string reads as `{ref: <string>}`. When no author was stated and the
    surface is one a person or agent authored, `by` falls back to the
    `MATHEMA_CLAIM_SOURCE` environment (the identity that ran the
    verification), so records produced by an agent carry their origin."""
    from .records import row_source
    surface = row_source(meta, note)
    block = {"surface": _AUTHORED_SURFACES.get(surface, surface)}
    carried = (meta or {}).get("mathema.authored")
    if isinstance(carried, str):
        carried = {"ref": carried}
    for k, v in (carried or {}).items():
        if k != "surface" and v is not None:
            block[k] = v
    if "by" not in block and block["surface"] not in (
            "suggested", "builtin", "compendium", "unknown"):
        # optional author identity (the model, harness, or git username
        # that proposed the claim), distinct from the surface it was
        # written on and the route it was checked by. Absent unless a
        # caller states it, on the claim's authored statement or the
        # MATHEMA_CLAIM_SOURCE environment a harness sets.
        author = os.environ.get("MATHEMA_CLAIM_SOURCE")
        if author:
            block["by"] = author
    return block



def _math_section(lifted) -> dict:
    """Intent:
        The record's `math` block for a lifted closed form: both
        rendered projections plus the exact `srepr` when the lift is a
        single sympy expression.
    """
    import sympy
    section = {"unicode": lifted.unicode, "latex": lifted.latex}
    expr = getattr(lifted, "expr", None)
    section["srepr"] = (sympy.srepr(expr)
                        if isinstance(expr, sympy.Basic) else None)
    return section

def to_spec(ex, include_suggestions: bool = False) -> dict:
    """A `mathema.Record` (or anything with the same `.facts`/`.probes`/
    `.lifted` shape) as a plain dict conforming to
    v0.2.0/record-schema.md: name, signature, intent, identity hashes,
    the (currently always-empty in v0.1) `math`/`concepts` fields, and
    the reasoning chain. `dump_yaml()`/`save_spec()` turn this into the
    actual on-disk record. `meta` is record-schema.md's own namespaced
    extension field, merged from two sources: `meta.notes` (from a
    docstring `Notes:` block, see docstring.py) and `Record.meta`
    itself (e.g. `meta["mathema.diagnostic_report"]`, opt-in only,
    see diagnostics.py), included only when at least one of the two
    is actually present, so a record with neither doesn't get a
    `meta: {}` line."""
    from . import __version__
    from .conjecture import DEFAULT_TOLERANCE

    f = ex.facts
    spec: dict = {
        # the dispatch key a consumer reads before anything else; the
        # same version lineage.CDD_spec_version states, hoisted to the
        # top level so dispatching needs no nested read
        "schema_version": SPEC_VERSION,
        "name": f.name,
        "signature": f.signature,
        "intent": f.doc_intent,
        # the grammar every claim statement in this record is written
        # in unless a row states its own (verified-schema.md's own
        # inherit-from-the-tool rule)
        "grammar": "mathema",
        # the closeness default in force for every claim in this record
        # that states no tolerance of its own (a per-claim `tolerance`
        # or an epsilon written into the law overrides it)
        "tolerance": DEFAULT_TOLERANCE,
        "identity": {"form": f.form, "sig": f.sigh,
                     "tier": f.tier,
                     # whether real source was analyzed, as opposed to
                     # a documentation-only record: "nothing proved"
                     # and "nothing to read" are different facts
                     "source_available": f.tree is not None,
                     "pure": f.is_pure},
        # unicode/latex are the human projections; srepr is the exact,
        # re-parseable form (sympy.sympify round-trips it), the one a
        # consumer can compute with. A tuple-valued lift has no single
        # expression, so srepr stays null there.
        "math": (_math_section(ex.lifted) if ex.lifted else None),
        "claims": [],
        "concepts": [t.name for t in ex.concepts] if ex.concepts else [],
        "references": group_references(f.doc_refs),
        "reasoning": reasoning_chain(ex),
        "lineage": {"generated_by": f"mathema {__version__}",
                    "CDD_spec_version": SPEC_VERSION,
                    "date": datetime.date.today().isoformat()},
    }
    from ._scan import uses_legacy_named_filled
    if not uses_legacy_named_filled():
        # the stored text of each claim keeps the missing values it
        # names, so a stored text is never one an earlier build wrote
        spec["lineage"]["named_values"] = "kept"  # :draft
    from .runtime_types import identity_entries
    runtime = identity_entries(f)
    if runtime:
        # each parameter realised as something other than a list: the
        # runtime type, the evidence it was read from, and the library
        # version whose semantics the evidence holds under
        spec["identity"]["runtime_types"] = runtime
    deps = list(getattr(ex, "dependencies", None) or [])
    if deps:
        # one-deep callee records (inventory.function_dependencies):
        # written as their own section so freshness checks and agent
        # navigation (file + line, never grepping) read from the
        # record itself. `record()` annotates each with its freshness
        # against the store at write time.
        spec["dependencies"] = deps
    if f.tree is not None:
        from .inventory import _raised_exception_names
        raised = _raised_exception_names(f.tree)
        if raised:
            # the exception surface, persisted: half of what an intent
            # acceptance binds to (signature + raises + the text)
            spec["raises"] = raised
    meta = dict(getattr(ex, "meta", None) or {})   # Record.meta, e.g. "mathema.diagnostic_report", opt-in only
    if f.doc_notes:
        meta["notes"] = f.doc_notes
    if f.doc_intent:
        # intent is its own function-level section of the record, not a
        # claim. The rung ladder is declared -> documented, and
        # "documented" is a HUMAN act (mathema accept --intent), any
        # stated intent, an explicit Intent: block included, sits at
        # "declared" until a person accepts it. record() upgrades the
        # tag when a live (non-stale) intent acceptance stands.
        meta["mathema.intent_provenance"] = "declared"
    from .koine.facts import provenance
    body = provenance(f)
    if body:
        # where a body that arrived as KOINE came from: its frontend
        # and its koine_hash, which freshness watches
        meta["mathema.provenance"] = body
    if meta:
        spec["meta"] = meta
    if ex.lifted:
        for d in ex.lifted.derived:
            spec["claims"].append({"name": d.concept, "statement": d.statement,
                                   "verdict": "derived", "condition": d.condition,
                                   "sketch": d.sketch})
    record_grammar = spec.get("grammar")
    for p in ex.probes:
        # A row carries only what it actually has. The optional fields
        # below are omitted when null/empty rather than written as
        # placeholders, `condition` is kept only on a derive row (where it
        # is the proof's own quantifier and can differ from the statement),
        # and per-row `grammar` is written only when it differs from the
        # record's, since the text and the record header already carry the
        # rest. `route` (record-schema.md's own field) is an open string, a
        # subroute (e.g. "derive:extensive", "probe:semi_analytical") when
        # the Probe's adjudication states one.
        row = {"name": p.name}
        if p.statement:
            # a machine diagnostic (a probe-gap skip, the dependency
            # freshness fact) asserts no law and carries no statement;
            # its reason rides `note`
            row["statement"] = p.statement
        from .conjecture import grouped_verdict
        row["verdict"] = grouped_verdict(p.verdict, p.meta)
        if p.n:
            row["n"] = p.n
        if p.counterexample is not None:
            row["counterexample"] = p.counterexample
        if p.note:
            row["note"] = p.note
        if p.sketch:
            row["sketch"] = p.sketch
        if p.condition and (is_proof_route(p.route)
                            or p.condition.startswith("let |inf| be ")):
            row["condition"] = p.condition
        row["route"] = p.route
        # where the claim came from: an object whose `surface` names the
        # authoring surface (the one always-known fact) and whose other
        # keys carry whatever origin detail rode the claim's meta
        row["authored"] = authored_block(p.meta, p.note or "")
        # the statement's own structured projection: machines read this, the
        # text re-parses to it
        if p.domain:
            row["domain"] = p.domain
        if p.grammar and p.grammar != record_grammar:
            row["grammar"] = p.grammar
        if p.tolerance is not None:
            row["tolerance"] = p.tolerance
        # the stratum rides meta on disk (a namespaced key needs no
        # schema change at spec v0.2.0; promotion to a row field is a
        # v0.3 matter), so the live field folds in here and claim_row
        # reads either shape identically
        row_meta = ({**(p.meta or {}), "mathema.stratum": p.stratum}
                    if getattr(p, "stratum", None) else (p.meta or None))
        if row_meta and isinstance(row_meta.get("mathema.policy"), dict):
            # a policy row's record states what it has, no empty fields
            row_meta = {**row_meta, "mathema.policy": {
                k: v for k, v in row_meta["mathema.policy"].items()
                if v is not None and v != ""}}
        if row_meta:
            row["meta"] = row_meta
        source = (p.meta or {}).get("mathema.surface")
        if not include_suggestions and not (p.meta or {}).get("mathema.policy") and (
                source == "mathema"
                or str(p.note or "").startswith("conjectured by mathema")):
            # a suggestion mathema volunteered is an AUTHORING-surface
            # helper, not a record of fact: it never enters the
            # verified layer at all (the missing-value policy rows are
            # the exception: they are the function's recorded posture). Adoption (mathema claims --adopt)
            # writes it into the declared spec, where it becomes an
            # ordinary claim adjudicated and gated like any other.
            continue
        spec["claims"].append(row)
    return spec


#: the longest mapping key, in characters of its YAML text, a YAML
#: reader accepts as an implicit key
_KEY_LIMIT = 1024


def _needs_escape(ch: str) -> bool:
    """Whether `ch` must be written as an escape inside a double-quoted
    YAML scalar: a quote or backslash, a line break, a control
    character, a byte-order mark, or a character outside YAML's
    printable set; everything else stands as itself."""
    if ch in '"\\\x85\u2028\u2029\ufeff':
        return True
    return not ("\x20" <= ch <= "\x7e" or "\xa0" <= ch <= "\ud7ff"
                or "\ue000" <= ch <= "\ufffd" or "\U00010000" <= ch <= "\U0010ffff")


def _escape(ch: str) -> str:
    """Intent:
        `ch` as a YAML double-quoted escape: `\\"` and `\\\\` for a
        quote and a backslash, `\\n` and `\\t` for a line feed and a
        tab, else its code point as `\\xXX`, `\\uXXXX` or
        `\\UXXXXXXXX`.

    Raises:
        ValueError: `ch` is a lone surrogate, which no YAML reader
            mathema uses reads back.
    """
    if ch in '"\\':
        return "\\" + ch
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    code = ord(ch)
    if 0xD800 <= code <= 0xDFFF:
        raise ValueError(f"a lone surrogate (U+{code:04X}) has no YAML spelling")
    if code <= 0xFF:
        return f"\\x{code:02X}"
    if code <= 0xFFFF:
        return f"\\u{code:04X}"
    return f"\\U{code:08X}"


def _quoted(text: str) -> str:
    """Intent:
        `text` as a double-quoted YAML scalar that reads back as `text`.

    Raises:
        ValueError: `text` holds a lone surrogate.
    """
    return '"' + "".join(_escape(ch) if _needs_escape(ch) else ch
                         for ch in text) + '"'


@functools.lru_cache(maxsize=4096)
def _bare_key_reads_back(key: str) -> bool:
    """Whether `key` written bare as a mapping key reads back as the
    same string under every YAML reader mathema reads records with
    (`null`, `true`, `1` and `a: b` do not), standing first in a
    mapping or first in a list item."""
    import yaml
    if any(_needs_escape(ch) for ch in key):
        return False
    loaders = {yaml.SafeLoader, _SAFE_LOADER}
    try:
        return all(yaml.load(text, Loader=loader) == want
                   for loader in loaders
                   for text, want in ((f"{key}: 0", {key: 0}),
                                      (f"- {key}: 0", [{key: 0}])))
    except yaml.YAMLError:
        return False


def _shown_key(k) -> str:
    """A key or value as an error message names it: its repr, cut at
    60 characters."""
    text = repr(k)
    return text if len(text) <= 60 else text[:57] + "..."


def _key(k) -> str:
    """Intent:
        A mapping key as YAML text: bare when it reads back as itself,
        else in the form `_scalar` gives its value.

    Raises:
        ValueError: a key no YAML reader reads back as itself: one not
            a string, a number, a boolean or None, one holding a lone
            surrogate, or one longer than a reader takes as a key. The
            message names the key.
    """
    if k is not None and not isinstance(k, (str, int, float)):
        raise ValueError(f"record key {_shown_key(k)} cannot be written: a "
                         f"{type(k).__name__} key does not read back from "
                         f"YAML; use a string")
    if isinstance(k, str) and _bare_key_reads_back(k):
        return k
    try:
        text = _quoted(k) if isinstance(k, str) else _scalar(k)
    except ValueError as exc:
        raise ValueError(f"record key {_shown_key(k)} cannot be written: "
                         f"{exc}") from None
    if len(text) > _KEY_LIMIT:
        raise ValueError(f"record key {_shown_key(k)} cannot be written: its "
                         f"YAML text is {len(text)} characters, and a YAML "
                         f"reader takes a key of at most {_KEY_LIMIT}")
    return text


def _word_keys(node):
    """Intent:
        `node` with every mapping key YAML read as null or a boolean
        given back as its word (`null`, `true`, `false`), at any depth.

    Notes:
        A record written before keys were quoted holds `null:` bare,
        which reads as None.
    """
    if isinstance(node, dict):
        return {({None: "null", True: "true", False: "false"}[k]
                 if k is None or isinstance(k, bool) else k): _word_keys(v)
                for k, v in node.items()}
    if isinstance(node, list):
        return [_word_keys(v) for v in node]
    return node


def _dump(value, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return pad + "{}\n"
        out = ""
        for key, v in value.items():
            k = _key(key)
            if isinstance(v, (dict, list)) and v:
                out += f"{pad}{k}:\n" + _dump(v, indent + 1)
            elif isinstance(v, list):      # empty list: inline [], not the
                out += f"{pad}{k}: []\n"   # *string* "[]" _scalar() would emit
            elif isinstance(v, dict):
                out += f"{pad}{k}: {{}}\n"
            else:
                out += f"{pad}{k}: {_scalar(v)}\n"
        return out
    if isinstance(value, list):
        if not value:
            return pad + "[]\n"
        out = ""
        for item in value:
            if isinstance(item, (dict, list)) and item:
                body = _dump(item, indent + 1)
                first, _, rest = body.partition("\n")
                out += f"{pad}- {first.lstrip(' ')}\n" + (rest if rest.strip() else "")
            else:
                out += f"{pad}- {_scalar(item)}\n"
        return out
    return pad + _scalar(value) + "\n"


#: the most decimal digits Python converts between an int and text by
#: default; a longer int's decimal text cannot be read back by a reader
#: running under that default
_INT_DECIMAL_DIGITS = getattr(sys.int_info, "default_max_str_digits", 4300)


def _int_text(v: int) -> str:
    """Intent:
        `v` as a YAML int that reads back as `v`: its decimal text when
        that has at most `_INT_DECIMAL_DIGITS` digits, else its YAML
        hexadecimal spelling (`0x...`, signed `-0x...`), which YAML
        readers convert in base 16, a base Python's int digit limit
        does not apply to.

    Notes:
        The digit count is bounded from the bit length, so no decimal
        conversion past the limit is attempted.
    """
    # a b-bit int has at most ceil(b * log10(2)) decimal digits
    if v.bit_length() * 0.30103 < _INT_DECIMAL_DIGITS - 1:
        return int.__repr__(v)
    try:
        text = int.__repr__(v)
    except ValueError:
        text = None
    if text is not None and len(text.lstrip("-")) <= _INT_DECIMAL_DIGITS:
        return text
    return ("-" if v < 0 else "") + "0x" + format(abs(v), "x")


def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        r = float.__repr__(v)
        if r in ("inf", "-inf", "nan"):
            return {"inf": ".inf", "-inf": "-.inf", "nan": ".nan"}[r]
        if "e" in r and "." not in r.split("e", 1)[0]:
            # yaml's float form needs a dot in the mantissa: repr's
            # dotless "1e-09" reads back as a string, not a number
            mantissa, exponent = r.split("e", 1)
            r = f"{mantissa}.0e{exponent}"
        return r
    if isinstance(v, int):
        return _int_text(v)
    try:
        return _quoted(str(v))
    except ValueError as exc:
        raise ValueError(f"record value {_shown_key(str(v))} cannot be "
                         f"written: {exc}") from None


def dump_yaml(spec: dict) -> str:
    """Render a spec dict (from `to_spec()`) as YAML text, ready to
    write to disk."""
    return _dump(spec)


def write_yaml(path: str, data: dict, header: str | None = None) -> str:
    """Write one YAML document with an optional leading `#` comment
    block (one `# ` line per header line, so a multi-line header stays
    a comment), creating the parent directory first, the one shared
    spelling of every store write (specs, machine records, declared
    stubs, suggested claims). Returns `path`.

    The write is atomic (see `atomic_write_text`): an interrupted or
    failed write leaves the previous file exactly as it was."""
    text = ""
    if header:
        text = "".join(f"# {line}\n" if line else "#\n"
                       for line in header.splitlines())
    return atomic_write_text(path, text + dump_yaml(data))


def atomic_write_text(path: str, text: str) -> str:
    """Intent:
        Replace the file at `path` with `text`, encoded as UTF-8, all
        at once (`atomic_write_bytes`). Returns `path`.
    """
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_bytes(path: str, data: bytes) -> str:
    """Intent:
        Replace the file at `path` with `data` all at once, creating
        the parent directory first. The bytes go to a temporary file
        in the same directory, are flushed to disk, and are renamed
        over `path`; a rename within one filesystem is atomic, so a
        reader (or an interrupted run) sees either the old file or the
        new one, never a truncated one. An existing file's permission
        bits carry over, and the run scope forgets what it kept from
        the file (`_run_scope.wrote`). Returns `path`.
    """
    import tempfile
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d or ".",
                               prefix=f".{os.path.basename(path)}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if os.path.exists(path):
            os.chmod(tmp, os.stat(path).st_mode & 0o7777)
        else:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _run_scope.wrote(path)
    return path


def save_spec(ex, path: str) -> str:
    """Write `ex`'s spec (`to_spec(ex)`) to `path` as YAML, keyed by
    the function's own name, with a header comment naming the identity
    hash it binds to. Returns `path`."""
    return write_yaml(path, {ex.facts.name: to_spec(ex)},
                      header=f"mathema spec: decoupled from implementation; "
                             f"binds to form {ex.facts.form}")


# ---------------------------------------------------------------------------
# The spec store: two shapes, two file sets, kept genuinely separate
#
# This mirrors claim-driven-development's own split between
# declared-schema.md and verified-schema.md, which are deliberately two
# different shapes, not two layers of one merged blob: a declared entry is
# what's written *before anything runs* (intent, claims, no identity, a
# hash is a fact about checked code, not a thing a human declares), and a
# verified entry is what a checking tool writes *after* adjudication
# (identity.form/sig, per-claim verdicts). Conflating them one merged-blob
# key at a time is a trap: a declared file that only ever states `claims`
# would silently blot out the verified layer's `identity.form` for that
# key, breaking the one thing (`mathema verify`'s freshness diff) that
# depends on that hash surviving. So:
#
#   load_declared(), *.claims.yaml, claims/*.yaml, claimspec.yaml, anywhere
#                      in the tree, any number of files, even several for
#                      the same function in different grammars: claims
#                      merge by claim name across files (deeper file wins
#                      per claim), a file-level `grammar` field sets that
#                      file's default dialect. Never carries `identity`.
#   load_verified() , .mathema/verified/<key>.yaml, one machine-written file
#                       per function (what `record()` produces), the file
#                       named by `record_file_name(key)`. This, and
#                       only this, is the freshness baseline.
#   load_specs()    ; a read-only, display-only merge of the two, for
#                       `mathema status` and human introspection. Anything
#                       that decides what to adjudicate or whether code has
#                       changed must call load_declared()/load_verified()
#                       directly, never this merged view.
#
# Keys are dotted names (module.qualname) so many files share one namespace.
# ---------------------------------------------------------------------------

def claims_fingerprint(raw_claims: list, grammar: str = "mathema",
                       fn=None) -> str:
    """A stable hash of a declared claim set's portable identity. For
    each claim, its `fingerprint_text` (the canonical ascii rendering
    of the parsed claim, advisory `-->` regions stripped) beside the
    small metadata that changes how it is checked (`name`, `route`,
    `tolerance`), under a `grammar=` header.

    The portability contract is the GRAMMAR, not a field encoding: two
    conformant tools, whatever language they are written in, compute
    the same fingerprint by parsing any accepted spelling of a claim
    and emitting the one canonical ascii form. Where the quantifier
    was written (inline `for ...` text, or a split-out `domain` field),
    which glyphs spelled it, and which internal shape a bound landed in
    are all spelling, and spelling never changes identity. A dialect of
    the grammar (`mathema/linalg`, `mathema/language`) is the same
    parser: its name is a stamp the parse gives a claim, or one a
    claims file writes, and either way a claim in a dialect is read and
    named as `mathema` here. A null grammar reads as none given. A
    statement in a foreign grammar (a per-claim or per-set `grammar`
    that is neither "mathema" nor one of its dialects) cannot be parsed
    here and is hashed as its verbatim bytes under its own name instead:
    opaque, but stable.

    A mathema-grammar statement that does not parse cannot be
    fingerprinted: that raises, loudly, at the caller. A claim set
    whose identity cannot be computed must never be silently treated
    as unchanged (or as changed).

    `mathema verify` uses this alongside the form hash: unchanged code
    plus an unchanged claim set is what "fresh" actually means. With
    `fn`, each claim's bindings are completed from its annotations
    first, so a claim and its record's canonical text hash alike."""
    import hashlib

    def sort_key(c):
        return c.get("name") or c.get("statement") or c.get("law") or ""

    grammar = _identity_grammar(grammar or "mathema")
    parts = [f"grammar={grammar}"]
    for c in sorted(raw_claims or [], key=sort_key):
        cgrammar = _identity_grammar(c.get("grammar") or grammar)
        statement = (c.get("statement") or c.get("law") or "").strip()
        if cgrammar == "mathema":
            from ._annotation_text import complex_parameters
            from .grammar import complex_in_view
            from .sync import _completed
            with complex_in_view(complex_parameters(fn)):
                statement = fingerprint_text(_completed(
                    _declared_conjecture(c, grammar), fn))
        parts.append(f"{c.get('name', '')}|{statement}|{c.get('route', 'best')}"
                     f"|{cgrammar}|{c.get('tolerance')}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


def _identity_grammar(grammar: str) -> str:
    """Intent:
        The grammar a claim's identity is taken under: "mathema" for
        "mathema" and each of its dialects (`mathema/<dialect>`), any
        other grammar as it is named.
    """
    from .conjecture import GRAMMAR
    return GRAMMAR if grammar.startswith(GRAMMAR + "/") else grammar


def stored_claims_fingerprint(raw_claims: list, grammar: str = "mathema",
                              fn=None) -> str:
    """Intent:
        The value a record stores as `identity.claims_fingerprint`, the
        one a sweep compares to decide freshness: the claim set's
        `claims_fingerprint` combined with mathema's reasoning version
        (`_rules.reasoning_version_in_force`). Under version 0 it is the claims
        fingerprint itself, so a record written before the reasoning version
        existed reads as written under 0; raising the number moves
        every stored value, so each record is checked again once.
    """
    import hashlib

    from ._rules import reasoning_version_in_force
    pure = claims_fingerprint(raw_claims, grammar, fn)
    rules = reasoning_version_in_force()
    if not rules:
        return pure
    return hashlib.sha256(f"{pure}|rules={rules}".encode()).hexdigest()[:12]


# :draft
def recorded_claims(entry: "dict | None") -> list:
    """Intent:
        The authored claims a verified record holds, rebuilt from its
        live rows as the claim dicts its fingerprint was made over:
        name, the row's statement (its canonical text; for a row whose
        printed domain leaves a named missing value out, the claim as
        written, kept beside it), the route it was authored with, and
        any grammar or tolerance the row states.
        Rows mathema adds (suggestions, built-in and type rows, float
        companions, `dependencies_current`) are left out.
    """
    out = []
    for row in (entry or {}).get("claims") or []:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        meta: dict = row["meta"] if isinstance(row.get("meta"), dict) else {}
        statement = (meta.get("mathema.statement_as_written")  # :draft
                     or row.get("statement") or row.get("law"))
        if (not statement or row.get("name") == "dependencies_current"
                or meta.get("mathema.surface") in ("mathema", "builtin", "types")
                or meta.get("mathema.companion_of")):
            continue
        rebuilt = {"name": row["name"], "statement": statement,
                   "route": authored_route(row)}
        for field_name in ("grammar", "tolerance"):
            if row.get(field_name) is not None:
                rebuilt[field_name] = row[field_name]
        out.append(rebuilt)
    return out


def recorded_claims_fingerprint(entry: "dict | None", fn=None) -> "str | None":
    """Intent:
        The stored fingerprint (`stored_claims_fingerprint`), under the
        rules in force now, of the claims a verified record holds (`recorded_claims`), or None when one of
        them cannot be fingerprinted.
    """
    from .sync import as_recorded
    claims = [{**c, "statement": as_recorded(c).get("statement")}
              for c in recorded_claims(entry)]
    try:
        return stored_claims_fingerprint(
            claims, (entry or {}).get("grammar") or "mathema", fn)
    except Exception:
        return None


# :draft
def written_under_earlier_rules(entry: "dict | None", fn=None) -> bool:
    """Intent:
        Whether a verified record was written under an earlier reasoning
        version than the one in force (`_rules`): its stored claims
        fingerprint is not the fingerprint, under the rules now, of the
        claims it holds. A record with no stored fingerprint, or whose
        claims cannot be fingerprinted, reads as earlier.
    """
    stored = ((entry or {}).get("identity") or {}).get("claims_fingerprint")
    if not stored:
        return True
    return recorded_claims_fingerprint(entry, fn) != stored


def _declared_conjecture(c: dict, default_grammar: str = "mathema"):
    """Intent:
        One declared claim dict as the Conjecture it states, the one
        construction `entry_claims()` and `claims_fingerprint()` both
        go through, so loading and identity can never parse the same
        row two different ways. The statement text wins where it and
        the side fields overlap (`setdefault` on each domain key).
    """
    from .conjecture import claim as _claim
    from .grammar import domain_bound_from_json

    meta = c.get("meta")
    authored = c.get("authored")
    if authored is not None:
        # the declared layer's statement of origin rides the claim's
        # meta into adjudication, so the verified row can carry it
        # (a bare string is the v0.1.0 spelling of `ref`)
        meta = dict(meta or {})
        meta.setdefault("mathema.authored",
                        {"ref": authored} if isinstance(authored, str)
                        else authored)
    cj = _claim(c.get("statement") or c.get("law"), name=c.get("name"),
                source=c.get("source", c.get("family", "declared")),
                route=c.get("route", "best"),
                grammar=c.get("grammar") or default_grammar or "mathema",
                funcs=c.get("funcs"),
                tolerance=c.get("tolerance"),
                pseudo_infinity=c.get("pseudo_infinity"),
                meta=meta)
    if c.get("trials") is not None:
        from dataclasses import replace as _replace
        cj = _replace(cj, trials=int(c["trials"]))
    for param, b in (c.get("domain") or {}).items():
        cj.domain.setdefault(param, domain_bound_from_json(b))
    # a call-site claim's in-hand callables (check() carries them under
    # this in-memory-only key; a loaded YAML row never has it) beat the
    # serialized dotted refs, which are only their fallback spelling
    for name, target in (c.get("__live_funcs__") or {}).items():
        cj.funcs[name] = target
    if c.get("__written__"):
        from dataclasses import replace as _replace
        cj = _replace(cj, written=c["__written__"])
    return cj


def _git_commit(root: str) -> "str | None":
    """Intent:
        The repository's HEAD commit at record time, best-effort,
        None outside a git repo or when git is unavailable. Stamped
        into lineage so a historical claim can point at the code
        state its last valid adjudication saw.
    """
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root or ".",
                             capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and len(sha) == 40 else None


_INTEGRITY_SCHEME = "v2"


def _acceptance_summary(row: dict) -> str:
    """Intent:
        A claim row's acceptance as the checksum sees it: the
        disposition, the key id of any credential that verified it, and
        whether it has gone stale.
    """
    accepted = row.get("accepted")
    if not isinstance(accepted, dict):
        return ""
    vb = accepted.get("verified_by") or {}
    return (f"{accepted.get('as', '')}:{vb.get('key', '')}"
            f":{1 if accepted.get('stale') else 0}")


def _legacy_integrity_checksum(entry: dict) -> str:
    """Intent:
        The checksum a record carries when it was stamped before the
        current scheme: sorted (claim name, verdict, acceptance) triples
        plus the form hash and any lock stamp, as a bare 16-hex digest.
        Kept so a record stamped that way still verifies unchanged.
    """
    import hashlib
    rows = sorted((c.get("name") or "", c.get("verdict") or "",
                   _acceptance_summary(c))
                  for c in entry.get("claims") or [])
    basis = "|".join(f"{n}={v};{a}" for n, v, a in rows)
    basis += f"#form={(entry.get('identity') or {}).get('form', '')}"
    locked = entry.get("locked")
    if isinstance(locked, dict):
        basis += f"#locked={locked.get('form', '')}"
    return hashlib.sha256(basis.encode()).hexdigest()[:16]


def integrity_checksum(entry: dict) -> str:
    """Intent:
        The tamper-evidence checksum over a verified entry's material
        content, spelled `v2:<16 hex>`. It covers, for every live claim
        row, what the claim states (name, statement, domain, route,
        tolerance), its verdict and its acceptance (as, verified_by
        key, staleness); every row of the `discoveries`, `historical`
        and `superseded` sections the same way; the form hash, the
        claims fingerprint, the intent acceptance and any lock stamp.
        A hand edit to any of these, including a row added to a
        retirement section, trips the mismatch. Notes, sketches and
        meta are free to be reformatted.
    Notes:
        The digest is unkeyed, so it detects an edit made without
        recomputing it; anyone who can run the computation can restamp
        a record. A mismatch warns, and under a policy with
        `require_verification` it fails the sweep.
    """
    import hashlib
    import json

    def _row(section: str, c: dict) -> str:
        if not isinstance(c, dict):
            return f"{section}|{json.dumps(c, sort_keys=True, default=str)}"
        fields = {"name": c.get("name") or "",
                  "statement": c.get("statement") or c.get("law") or "",
                  "verdict": c.get("verdict") or "",
                  "route": c.get("route") or "",
                  "tolerance": c.get("tolerance"),
                  "domain": c.get("domain"),
                  "superseded_by": c.get("superseded_by"),
                  "accepted": _acceptance_summary(c)}
        return f"{section}|" + json.dumps(fields, sort_keys=True,
                                          default=str)

    parts = sorted(_row("claims", c) for c in entry.get("claims") or [])
    for section in ("discoveries", "historical", "superseded"):
        parts.extend(sorted(_row(section, c)
                            for c in entry.get(section) or []))
    identity = entry.get("identity") or {}
    parts.append(f"#form={identity.get('form', '')}")
    parts.append(f"#claims_fingerprint="
                 f"{identity.get('claims_fingerprint', '')}")
    intent_accepted = entry.get("intent_accepted")
    if isinstance(intent_accepted, dict):
        parts.append("#intent=" + _acceptance_summary(
            {"accepted": {"as": "documented", **intent_accepted}}))
    locked = entry.get("locked")
    if isinstance(locked, dict):
        parts.append(f"#locked={locked.get('form', '')}")
    digest = hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]
    return f"{_INTEGRITY_SCHEME}:{digest}"


def integrity_matches(entry: dict) -> "bool | None":
    """Intent:
        Whether a verified entry's contents match its stored integrity
        checksum, under whichever scheme stamped it: a `v2:` checksum
        is compared with `integrity_checksum`, a bare digest with the
        earlier scheme. None when the entry carries no checksum at all.
    """
    stored = (entry.get("identity") or {}).get("integrity")
    if not stored:
        return None
    stored = str(stored)
    if stored.startswith(f"{_INTEGRITY_SCHEME}:"):
        return integrity_checksum(entry) == stored
    return _legacy_integrity_checksum(entry) == stored


def pin_summary(entry: dict) -> "dict | str":
    """Intent:
        A record-level statement of whether a HUMAN pin backs any of its
        acceptances, so the absence of one is stated (`"none"`) rather
        than left to be inferred from a missing field. A machine-verified
        record with no human sign-off is perfectly valid; this just makes
        that visible to a reviewer at a glance. When one or more
        acceptances carry a `verified_by`, the summary names the methods
        and key ids seen; the per-acceptance stamps remain authoritative.
    """
    methods: set = set()
    keys: set = set()

    def scan(acc):
        vb = (acc or {}).get("verified_by")
        if isinstance(vb, dict):
            if vb.get("method"):
                methods.add(vb["method"])
            if vb.get("key"):
                keys.add(vb["key"])

    for c in entry.get("claims") or []:
        scan(c.get("accepted"))
    scan((entry.get("identity") or {}).get("reconciled"))
    if not methods and not keys:
        return "none"
    return {"methods": sorted(methods), "keys": sorted(keys)}


def anchor_reachable(commit: "str | None", root: str = ".") -> "bool | None":
    """Intent:
        Whether a record's anchor commit (its `lineage.commit`, the HEAD
        it was stamped at) is still reachable from the current HEAD.
        True: it is an ancestor, the history is intact. False: it is not
        an ancestor or no longer exists at all, so the branch was rebased,
        force-updated, or the repository re-initialised since. None: it
        cannot be told (no anchor was stamped, or this is not a git repo).
    Notes:
        Git is a Merkle chain, so a rewritten or dropped commit changes
        every descendant's hash; an orphaned anchor is exactly that trace.
    """
    if not commit:
        return None
    import subprocess
    try:
        r = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=root or ".", capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    if r.returncode == 0:
        return True
    # 1: exists but not an ancestor; 128: the commit is gone entirely.
    # Both mean the anchor is not in this history line.
    return False if r.returncode in (1, 128) else None


def integrity_diagnosis(key: str, entry: dict, root: str = ".") -> str:
    """Intent:
        The advisory warning line when a verified record's contents no
        longer match its stored integrity checksum. It reads the record's
        anchor to name the LIKELY cause accurately (never accusing the
        author of hand-editing) and points at the fix that actually
        re-checks: a targeted re-verify, which re-adjudicates the key
        against the live code and re-stamps it. Reconciliation vouches
        for contents without checking them, so it stays documented
        under `mathema accept` for the deliberate, already-reviewed
        case rather than offered here as a peer of re-adjudication.
    """
    commit = (entry.get("lineage") or {}).get("commit")
    if anchor_reachable(commit, root) is False:
        cause = ("its provenance anchor is not in this history (the branch "
                 "was rebased, force-updated, or the repo re-initialised)")
    else:
        cause = ("its contents changed since mathema last stamped it (a "
                 "merge, a rebase, a stash, or an edited declared claim)")
    return (f"WARN {key}: the verified record's checksum no longer matches "
            f"its contents, {cause}. To check it again and re-stamp it, "
            f"run: mathema verify {key}")


def _relative_file(path: str, root_abs: str) -> "str | None":
    """A source path as a record states it: root-relative when the file
    lives under the project root (the same spelling index.yaml uses),
    and None when it does not. A path into site-packages or the
    interpreter is machine-specific; the dotted `key` beside it is the
    portable identity, so an out-of-root location is omitted rather
    than written as a `../../..` walk that no other checkout can
    follow."""
    ap = os.path.abspath(path)
    if ap == root_abs or ap.startswith(root_abs + os.sep):
        return os.path.relpath(ap, root_abs)
    return None


def _relativize_record_paths(spec: dict, root: str) -> None:
    """Intent:
        Every filesystem path a record carries, made portable at the
        one persist boundary that knows the root: `dependencies[].file`
        and the diagnostic report's motif/hazard `file` fields. Live
        in-process callers (`function_dependencies`, `diagnostics`)
        keep returning absolute paths; only what is written moves.
    """
    root_abs = os.path.abspath(root)

    def fix(row: dict) -> None:
        if row.get("file"):
            rel = _relative_file(row["file"], root_abs)
            if rel is None:
                row.pop("file", None)
            else:
                row["file"] = rel

    for dep in spec.get("dependencies") or []:
        fix(dep)
    diag = (spec.get("meta") or {}).get("mathema.diagnostic_report") or {}
    for section in ("motifs", "domain_hazards"):
        for row in diag.get(section) or []:
            fix(row)


def base_route(route: "str | None") -> str:
    """Intent:
        A route as a claim is authored with it: `probe`, `derive`,
        `derive:math_only` or `best`, the subroute of an evidence route
        (`derive:extensive`) dropped, and anything else read as `best`.
    """
    from .gates import MATH_ONLY_ROUTE
    if route == MATH_ONLY_ROUTE:
        return route
    route = (route or "best").split(":", 1)[0]
    return route if route in ("probe", "derive") else "best"


def _stamp_authored_routes(spec: dict, claims: list) -> None:
    """Intent:
        Record on each claim row the route its claim was authored
        with, as `authored.route`, beside the evidence route in
        `route`. A claim authored with the default route is proven or
        held by whichever route decided it, so the evidence route
        alone cannot say how the claim was written.
    """
    authored = {c.get("name"): base_route(c.get("route"))
                for c in claims if isinstance(c, dict) and c.get("name")
                and (c.get("statement") or c.get("law"))}
    for row in spec.get("claims") or []:
        route = authored.get(row.get("name"))
        if route is not None and row.get("statement"):
            row.setdefault("authored", {})["route"] = route


def authored_route(row: dict) -> str:
    """Intent:
        The route a verified row's claim was authored with: its
        `authored.route` when the row records one, otherwise the base
        of its evidence route, which is how a row written before the
        authored route was kept reads. A probe row whose meta records a
        derive attempt (`mathema.derive_status`) reads as `best`: the
        probe stood in for derive on a claim authored with the default
        route, since a derive-route claim never falls to the probe.
    """
    stated = (row.get("authored") or {}).get("route") \
        if isinstance(row.get("authored"), dict) else None
    if stated:
        return base_route(stated)
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    if base_route(row.get("route")) == "probe" \
            and "mathema.derive_status" in (meta or {}):
        return "best"
    return base_route(row.get("route"))


def record(ex, key: str | None = None, root: str = ".",
          claims: list | None = None, declared_intent: str | None = None,
          grammar: str = "mathema", fn=None,
          keep_rows: "list | None" = None) -> str:
    """Write this explanation into the machine layer of the project store:
    one file per function under .mathema/verified/. `claims` (the declared
    entry's raw claim dicts this record was checked against, if any) gets
    folded into `identity.claims_fingerprint` via
    stored_claims_fingerprint() above, so a later `mathema verify` can detect a claim being added or
    edited even when the code itself hasn't changed. Pass the raw declared
    dicts (as loaded from YAML), not Conjecture objects, the fingerprint
    must stay comparable across implementations, and Conjecture is a
    Python-only parse of that same declared shape. `grammar` is the
    declared entry's grammar (its own, else its file's), the grammar
    of every claim that names none.

    `declared_intent` (an `intent:` field on the declared entry this
    record was checked against, when one exists) fills the record's
    own `intent` when the docstring provided none, and stamps
    `meta["mathema.intent_provenance"]: declared`. Every stated intent
    starts on the `declared` rung; `documented` is the human act of
    accepting it (`mathema accept --intent`).

    `keep_rows` names claims whose row in the record already on disk is
    written again exactly as it stands, beside the rows `ex` gives (a
    claim this run did not check)."""
    key = key or getattr(ex.facts, "name", "unknown")
    path = record_path(verified_dir(root), key)
    if os.path.exists(path):
        _data, reason = read_verified_file(path)
        if reason is not None:
            raise UnreadableRecord(
                f"{os.path.relpath(path, root)} {reason}; it is left as it "
                f"is, since writing over it would drop the history it "
                f"holds. Repair it (keep every discoveries, historical "
                f"and superseded row from both sides of a merge), or "
                f"restore it from git, and run again")
    spec = to_spec(ex)
    spec["identity"]["claims_fingerprint"] = stored_claims_fingerprint(claims or [],
                                                                grammar, fn)
    _stamp_authored_routes(spec, claims or [])
    if declared_intent and not spec.get("intent"):
        # the declared layer's intent is the skeleton when the
        # docstring provides none, still the declared rung
        spec["intent"] = declared_intent
        spec.setdefault("meta", {})["mathema.intent_provenance"] = "declared"
    _relativize_record_paths(spec, root)
    _annotate_dependency_freshness(spec, root)
    _apply_verdict_history(spec, key, path)
    _drop_cause_only_triggers(spec)
    from .acceptance import carry_acceptance, carry_intent_acceptance
    carry_acceptance(spec, key, path)
    carry_intent_acceptance(spec, key, path)
    from .locks import load_locks
    lock_entry = load_locks(root).get(key)
    if lock_entry:
        # the record reflects the lock (and the integrity checksum
        # covers the stamp), so removing the meta entry by hand is
        # detectable; .mathema/meta/locks.yaml stays the source of
        # truth because records are rebuilt every sweep
        spec["locked"] = {k: lock_entry[k]
                          for k in ("form", "at", "by") if k in lock_entry}
    accepted_concepts = set(spec.get("concepts_accepted") or [])
    if accepted_concepts:
        # an accepted tag holds the documented rung: reflected on the
        # per-concept rows and in the provenance split
        for row in spec.get("concepts") or []:
            if isinstance(row, dict) and row.get("name") in accepted_concepts:
                row["source"] = "documented"
        sources = (spec.get("meta") or {}).get("mathema.concept_sources")
        if isinstance(sources, dict):
            documented = sorted(accepted_concepts
                                & set(sum(sources.values(), [])))
            if documented:
                sources["documented"] = documented
    if keep_rows:
        spec["claims"].extend(_prior_rows(path, key, keep_rows,
                                          {c.get("name") for c in spec["claims"]}))
    # deterministic claim order, so a re-adjudication never reorders rows
    # in the diff (identity and the checksum sort independently, so this is
    # purely for a clean file)
    claims = spec.get("claims")
    if isinstance(claims, list):
        claims.sort(key=lambda c: (c.get("name") or c.get("statement") or "")
                    if isinstance(c, dict) else "")
    # churn: when this record's material content (what the integrity
    # checksum covers) is unchanged from what is already on disk, keep the
    # prior lineage date and commit, so re-adjudicating an unchanged record
    # leaves the file byte-identical and produces no git diff
    new_integrity = integrity_checksum(spec)
    prior = None
    if os.path.exists(path):
        import yaml
        try:
            with open(path) as fh:
                prior = (yaml.load(fh, Loader=_SAFE_LOADER)
                         or {}).get(key)
        except Exception:
            prior = None
    prior_lineage = (prior or {}).get("lineage") or {}
    prior_stamp = ((prior or {}).get("identity") or {}).get("integrity")
    if prior is not None and prior_stamp and integrity_matches(
            {**spec, "identity": {**spec["identity"],
                                  "integrity": prior_stamp}}):
        if prior_lineage.get("date"):
            spec.setdefault("lineage", {})["date"] = prior_lineage["date"]
        spec.setdefault("lineage", {})["commit"] = \
            prior_lineage.get("commit", _git_commit(root))
    else:
        spec.setdefault("lineage", {})["commit"] = _git_commit(root)
    spec["identity"]["pin"] = pin_summary(spec)
    spec["identity"]["integrity"] = new_integrity
    out = write_yaml(path, {key: spec},
                     header=f"machine record; binds to form {ex.facts.form}")
    return out


def _prior_rows(path: str, key: str, names: list, have: set) -> list:
    """Intent:
        The live claim rows of the record at `path` for `key` named in
        `names` and not in `have`, as they stand on disk; none when the
        record does not exist or does not read.
    """
    import copy
    if not os.path.exists(path):
        return []
    data, reason = read_verified_file(path)
    if reason is not None or not isinstance(data, dict):
        return []
    rows = ((data.get(key) or {}).get("claims") or [])
    return [copy.deepcopy(r) for r in rows if isinstance(r, dict)
            and r.get("name") in set(names) and r.get("name") not in have]


def save_verified_entry(key: str, entry: dict, root: str = ".") -> str:
    """Intent:
        Write one verified-layer entry back to its file with a fresh
        integrity checksum: the single write path for a tool that
        amends a stored record (appending adjudicated rows, annotating
        provenance) rather than re-recording from a live check.

    Notes:
        The checksum covers what each claim states, its verdict and
        acceptance, the retirement rows and the form hash (see
        `integrity_checksum`), so an amendment touching any of those
        recomputes it honestly; everything else in the entry is
        written exactly as given.
    """
    entry.setdefault("identity", {})["integrity"] = integrity_checksum(entry)
    form = (entry.get("identity") or {}).get("form", "")
    path = record_path(verified_dir(root), key)
    return write_yaml(path, {key: entry},
                      header=f"machine record; binds to form {form}")




def _installed_outside(path: "str | None", root: str) -> bool:
    """Whether a source file (absolute, or relative to `root` as a
    record writes it) belongs to an installed library rather than the
    project at `root`: outside the root, or inside an installed packages
    directory under it (a project-local virtual environment)."""
    if not path:
        return False
    real = os.path.realpath(os.path.join(root, path))
    parts = real.split(os.sep)
    if "site-packages" in parts or "dist-packages" in parts:
        return True
    return not real.startswith(os.path.realpath(root) + os.sep)


def _dependency_file(dep: dict, root: str) -> "str | None":
    """The source file of a dependency: the one its entry names when
    that file exists (absolute, or relative to `root`), else the file of
    the module the function its key resolves to belongs to; None when
    neither is known."""
    named = dep.get("file")
    if named and os.path.isfile(os.path.join(root, named)):
        return named
    import inspect
    import sys

    from .conjecture import _resolve_func_ref
    try:
        obj = _resolve_func_ref(dep.get("key") or "")
        module = sys.modules.get(getattr(obj, "__module__", None) or "")
        return getattr(module, "__file__", None) or (
            inspect.getsourcefile(obj) if obj is not None else None)
    except Exception:
        return None


def _dependency_state(dep: dict, verified: dict,
                      root: "str | None" = None) -> str | None:
    """One function-kind dependency's freshness against the verified
    store: `current` (its record's form and body provenance match its
    live ones), `invalidated` (the function changed since its record:
    its form, or under the same form its body provenance), or
    `unverified` (no record). Freshness only: a callee whose claim
    regressed while its code did not change is `current`, the
    regression showing on the callee's own record.

    `None` for a dependency that carries no form (modules, signature
    callables) or is not a function: a class has no record of its own,
    its form and reach are compared against the ones this function's
    record stored when it was adjudicated. Given the project `root`, a
    callee installed outside it (the standard library, a third-party
    package) with no record is `None` too: the project's store records
    it only when a claims file states claims about it, and then it is
    compared like any other."""
    form = dep.get("form")
    key = dep.get("key")
    if not form or not key or dep.get("kind", "function") != "function":
        return None
    stored = verified.get(key)
    if stored is None:
        if root is not None and _installed_outside(_dependency_file(dep, root),
                                                   root):
            return None
        return "unverified"
    entry = stored.get("entry") or {}
    stored_form = (entry.get("identity") or {}).get("form")
    from .identity import same_form
    if not same_form(stored_form, form):
        return "invalidated"
    from .koine.facts import provenance_change
    moved = provenance_change(dep.get("provenance"),
                              (entry.get("meta") or {}).get("mathema.provenance"))
    return "current" if moved is None else "invalidated"


def _chain_functions(dependencies: list) -> dict:
    """Every function along the chains of `dependencies`, direct and
    reached, keyed by dotted key, each as a dependency entry carrying
    its live form."""
    out: dict = {}
    for dep in dependencies or []:
        if dep.get("kind", "function") == "function" and dep.get("key") and dep.get("form"):
            out[dep["key"]] = dep
        for r in dep.get("reaches") or []:
            if r.get("kind") == "function" and r.get("key") and r.get("form"):
                out.setdefault(r["key"], r)
    return out


def _chain_roots(changed: list[str], reaches: "dict[str, list[dict]]") -> list[str]:
    """The roots of a broken chain: each changed function whose own
    chain reaches no other changed function, the deepest place a
    change sits and so where reverifying starts."""
    moved = set(changed)
    return sorted(k for k in changed
                  if not moved & {r.get("key") for r in reaches.get(k) or []} - {k})


def _live_reach(key: str, known: dict) -> list[dict]:
    if known.get(key, {}).get("reaches") is not None:
        return known[key]["reaches"]
    from .conjecture import _resolve_func_ref
    from .inventory import dependency_reach
    try:
        obj = _resolve_func_ref(key)
    except Exception:
        return []
    return dependency_reach(obj) if obj is not None else []


#: the meta field of a `dependencies_current` line naming the state of
#: its chain: "current" (every function along it matches a verified
#: record), "changed" (one changed since its record), "pending" (one has
#: claims and no record yet) or "unclaimed" (one has no claims, and its
#: fingerprint is tracked through the caller's record)
CHAIN_STATE = "mathema.chain_state"  # :draft


#: `(root, key)` to the defining key of the function `key` names
_CANONICAL: dict = {}


def canonical_key(key: str, root: str = ".") -> str:  # :draft
    """Intent:
        The defining key of the function or class a dotted `key` names,
        `module.qualname` of the object it resolves to (`pkg.g`, a
        package's re-export of `pkg.core.g`, gives `pkg.core.g`), or
        `key` itself when it does not resolve or that defining key now
        names another object.
    """
    hit = _CANONICAL.get((root, key))
    if hit is not None:
        return hit
    found = key
    try:
        from .conjecture import _resolve_func_ref
        obj = _resolve_func_ref(key, root=root)
        obj = getattr(obj, "__func__", obj)
        module = getattr(obj, "__module__", None)
        qual = getattr(obj, "__qualname__", None)
        if module and qual and "<" not in qual:
            there = _resolve_func_ref(f"{module}.{qual}", root=root)
            # an alias of a function its name was later bound away from
            # (`g_v1 = g`, then `def g`) names another object there
            if getattr(there, "__func__", there) is obj:
                found = f"{module}.{qual}"
    except Exception:
        found = key
    _CANONICAL[(root, key)] = found
    return found


def _by_defining_key(verified: dict, root: str) -> dict:
    """Intent:
        `verified` with each record also found under the defining key of
        the function its key names (`canonical_key`), a key already
        present keeping its own record.
    """
    out = dict(verified)
    for key, info in verified.items():
        out.setdefault(canonical_key(key, root), info)
    return out


def _stale_through_chain(entry: dict, live: dict) -> bool:
    """Intent:
        Whether a record whose own form is current rests on a chain that
        moved: a function its stored dependencies list, directly or in
        their reach, whose live form (`live`, key to the dependency entry
        of the chain being checked, which holds every function the
        record's own chain reaches) differs from the stored one.
    """
    from .identity import same_form
    for d in entry.get("dependencies") or []:
        for e in [d, *(d.get("reaches") or [])]:
            k = e.get("key")
            if e.get("kind", "function") != "function" or k not in live:
                continue
            now = live[k].get("form")
            if e.get("form") and now and not same_form(e.get("form"), now):
                return True
    return False


def _claimed_keys(root: str) -> set:
    """Intent:
        The keys the project declares claims for (`load_declared`).
    """
    try:
        return set(load_declared(root))
    except Exception:
        return set()


def dependencies_current_probe(dependencies: list, root: str = ".",
                               claimed: "set | None" = None,
                               own: "str | None" = None):
    """Adjudicate the `dependencies_current` fact for one function: a
    machine-generated derive-route claim that every function along its
    dependency chain, the functions it calls and transitively the ones
    they and the classes it reads call, is current against its own
    verified record. Its state is `CHAIN_STATE`.

    Verdicts: `proven` when every one is current (vacuously, when there
    are none), state "current"; `falsified` when any changed since its
    record, state "changed", the counterexample naming the chain's roots
    (the deepest functions that changed, `mathema.chain_roots`), where
    reverifying starts; `unknown` when none changed but one that has
    claims (`claimed`, the declared keys when None) has no record yet,
    state "pending"; `proven` when the only functions with no record
    have no claims, state "unclaimed": a function with no claims has
    none to go out of date, and a change to it is caught through the
    chain the caller's record stores. The functions with no record are
    listed under `mathema.chain_unrecorded`. Freshness only: a callee's
    regression without a change does not break the chain. `own`, the
    key of the function asking, is never named as a changed callee: its
    own change is its record's to say."""
    from .records import Probe

    verified = _verified_view(root)
    chain = _chain_functions(dependencies)
    if chain and any(k not in verified for k in chain):
        verified = _by_defining_key(verified, root)
    states = {key: _dependency_state(dep, verified, root) for key, dep in chain.items()}
    for key, st in list(states.items()):
        if st != "current":
            continue
        entry = (verified.get(key) or {}).get("entry") or {}
        if _stale_through_chain(entry, chain):
            # a callee whose record stands on code that moved under it
            states[key] = "invalidated"
    checked = {k: st for k, st in states.items() if st is not None}
    note = "generated by mathema verify; checked against the verified store"
    meta = {"mathema.surface": "builtin"}
    if not checked:
        return Probe("dependencies_current", "", "proven",
                     route="derive", note=note,
                     meta={**meta, CHAIN_STATE: "current"},
                     sketch="no function dependencies, vacuously current")
    changed = sorted(k for k, st in checked.items()
                     if st == "invalidated" and k != own)
    if changed:
        # inside a cycle every changed function reaches another, and the
        # chain broke at all of them
        roots = (_chain_roots(changed, {k: _live_reach(k, chain) for k in changed})
                 or changed)
        rest = [k for k in changed if k not in roots]
        cx = "chain broken at " + ", ".join(roots) + ": changed since its record"
        if rest:
            cx += "; above it, also changed: " + ", ".join(rest)
        return Probe("dependencies_current", "", "falsified",
                     route="derive", note=note,
                     meta={**meta, "mathema.chain_roots": roots,
                           "mathema.chain_invalidated": changed,
                           CHAIN_STATE: "changed"},
                     counterexample=cx,
                     sketch="a function this one rests on changed since its "
                            "verified record")
    unrecorded = sorted(k for k, st in checked.items() if st == "unverified")
    if unrecorded:
        meta["mathema.chain_unrecorded"] = unrecorded
    if unrecorded and claimed is None:
        claimed = _claimed_keys(root)
    if unrecorded and claimed:
        claimed = set(claimed) | {canonical_key(k, root) for k in claimed}
    pending = sorted(k for k in unrecorded if k in (claimed or set()))
    if pending:
        names = ", ".join(pending)
        meta[CHAIN_STATE] = "pending"
        said = (f"pending: {names} {'has' if len(pending) == 1 else 'have'} "
                f"claims and no record yet; verify "
                f"{'it' if len(pending) == 1 else 'them'} with "
                f"mathema verify")  # :draft
        return Probe("dependencies_current", "", "unknown",
                     route="derive", note=said, meta=meta, sketch=said)
    if unrecorded:
        names = ", ".join(unrecorded)
        meta[CHAIN_STATE] = "unclaimed"
        said = (f"current over the code of {names}, which "
                f"{'has' if len(unrecorded) == 1 else 'have'} no claims; "
                f"{'its' if len(unrecorded) == 1 else 'their'} fingerprint "
                f"is tracked through this record")  # :draft
        return Probe("dependencies_current", "", "proven",
                     route="derive", note=said, meta=meta,
                     sketch=("every function along the dependency chain "
                             "with claims matches its verified record; "
                             + said))
    meta[CHAIN_STATE] = "current"
    return Probe("dependencies_current", "", "proven",
                 route="derive", note=note, meta=meta,
                 sketch=("every function along the dependency chain matches "
                         "its verified record"))


def _annotate_dependency_freshness(spec: dict, root: str) -> None:
    """Intent:
        Stamp each of the record's function dependencies with its
        freshness against the store (`_dependency_state`): `current`
        when its verified record matches its live form, `invalidated`
        when it changed since that record, `unverified` when it has
        none. A callee's regression without a change leaves it
        `current`. Classes carry no stamp: they have no record, and
        their chain is compared against the one this record stored.
    """
    deps = spec.get("dependencies") or []
    if not any(d.get("form") for d in deps):
        return
    verified = _verified_view(root)
    for dep in deps:
        state = _dependency_state(dep, verified, root)
        if state is not None:
            dep["freshness"] = state


def _triggers(spec: dict, prior_entry: dict) -> list[str]:
    """What changed between the prior record and this one, for a
    transition's cause: the triggers verify found
    (`meta["mathema.invalidated_by"]`), else the function's own form and
    its dependencies' chains as the two records store them."""
    stated = (spec.get("meta") or {}).get("mathema.invalidated_by")
    if stated is not None:
        return list(stated)
    from .identity import same_form
    out = []
    if not same_form((spec.get("identity") or {}).get("form"),
                     (prior_entry.get("identity") or {}).get("form")):
        out.append("form")

    def chains(entry):
        return {d.get("key"): d.get("chain") or d.get("form")
                for d in entry.get("dependencies") or [] if d.get("key")}
    if chains(spec) != chains(prior_entry):
        out.append("dependency")
    return out


#: triggers that name the cause of one run's moves and say nothing about
#: the record afterwards
_CAUSE_ONLY_TRIGGERS = ("reasoning-version", "newly-read")


def _drop_cause_only_triggers(spec: dict) -> None:
    """Intent:
        Remove, in place, from a record's `mathema.invalidated_by` the
        triggers that only name the cause of this run's moves
        (`_CAUSE_ONLY_TRIGGERS`), once its history is written.
    """
    meta = spec.get("meta") or {}
    stated = meta.get("mathema.invalidated_by")
    if stated:
        meta["mathema.invalidated_by"] = [
            t for t in stated if t not in _CAUSE_ONLY_TRIGGERS]


def _apply_verdict_history(spec: dict, key: str, path: str) -> None:
    """Intent:
        The record layer's memory: compare each claim's fresh verdict
        against the prior record at `path`, stamp
        `meta["mathema.previous_verdict"]` whenever the verdict changed,
        and keep the move as a transition beside the claim
        (`meta["mathema.transitions"]`, see `mathema.transitions`): its
        kind, its cause, the date and commit. The claim's verdict is
        always the fresh one. Open transitions carry forward until a
        person acknowledges them or the claim is back at the level it
        fell from. A claim whose statement changed is a different claim,
        and starts with no history.

    Notes:
        Runs at write time, in `record()`, because this is the one
        place that holds both the fresh adjudication and the history.
        A prior record written before 0.6.5 with the verdict
        `invalidated` is read as the verdict it fell to plus its
        regression (`transitions.read_invalidated_verdict`). Degrades
        to a plain write when the prior record can't be read.
    """
    if not os.path.exists(path):
        return
    try:
        import yaml
        with open(path) as fh:
            prior_doc = yaml.load(fh, Loader=_SAFE_LOADER) or {}
        prior_entry = prior_doc.get(key) or {}
        prior_claims = prior_entry.get("claims") or []
        prior_commit = (prior_entry.get("lineage") or {}).get("commit")
    except Exception:
        return
    import datetime
    from .transitions import carry, read_invalidated_verdict, transition
    prior, prior_meta, prior_statement = {}, {}, {}
    for pc in prior_claims:
        name = pc.get("name")
        if not name:
            continue
        verdict, meta = read_invalidated_verdict(pc.get("verdict") or "",
                                                 pc.get("meta") or {})
        prior[name], prior_meta[name] = verdict, meta
        prior_statement[name] = pc.get("statement") or pc.get("law")
    triggers = _triggers(spec, prior_entry)
    roots = (spec.get("meta") or {}).get("mathema.chain_moved")
    commit = (spec.get("lineage") or {}).get("commit")
    today = datetime.date.today().isoformat()
    for c in spec.get("claims") or []:
        name = c.get("name")
        if name not in prior or prior_statement.get(name) != (
                c.get("statement") or c.get("law")):
            continue
        meta = dict(c.get("meta") or {})
        # the last-supported pointer survives every rewrite: set when a
        # supported verdict is left behind, carried forward otherwise,
        # what a historical acceptance points at ("the commit when the
        # previous version of this truth held")
        carried = prior_meta[name].get("mathema.last_supported_commit")
        if carried:
            meta.setdefault("mathema.last_supported_commit", carried)
        prev, now = prior[name], c.get("verdict") or ""
        new = None
        if prev and prev != now:
            meta["mathema.previous_verdict"] = prev
            if classify_verdict(prev) in SUPPORTED_VERDICTS and prior_commit:
                meta["mathema.last_supported_commit"] = prior_commit
            new = transition(prev, now, triggers, commit=commit, at=today,
                             chain_moved=roots)
        kept = carry(prior_meta[name].get("mathema.transitions") or [], new,
                     now, commit=commit, at=today)
        if kept:
            meta["mathema.transitions"] = kept
        else:
            meta.pop("mathema.transitions", None)
        meta.pop("mathema.regressed_to", None)
        c["meta"] = meta


def resettle_history(claim: dict, verdict: str, triggers, *, before: str,
                     commit: "str | None", at: str,
                     chain_moved=None) -> None:
    """Re-derive one claim's history when its verdict is settled again
    after the record was written: `dependencies_current` is adjudicated
    against the completed store once the sweep is over. The move this
    run recorded from `before` is replaced by the move from `before` to
    `verdict`, and the transitions carried from earlier runs are read
    against `verdict` again. `chain_moved` is the run's moved chain
    roots, kept on the new move as `transitions.transition` keeps them."""
    from .transitions import carry, drop_move, transition
    meta = dict(claim.get("meta") or {})
    first = claim.get("verdict") or ""
    older = drop_move(meta.get("mathema.transitions") or [], before, first, at=at)
    for t in older:
        if isinstance(t.get("recovered"), dict) and t["recovered"].get("at") == at:
            t.pop("recovered")
    new = None
    if before != verdict:
        meta["mathema.previous_verdict"] = before
        new = transition(before, verdict, triggers, commit=commit, at=at,
                         chain_moved=chain_moved)
    else:
        meta.pop("mathema.previous_verdict", None)
    kept = carry(older, new, verdict, commit=commit, at=at)
    if kept:
        meta["mathema.transitions"] = kept
    else:
        meta.pop("mathema.transitions", None)
    claim["meta"] = meta
    claim["verdict"] = verdict


#: directories a claims-file scan never enters: tool, environment, build
#: and installed-package directories, and mathema's own store
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mathema",
              ".tox", "build", "dist", "site-packages"}


def _is_claim_file(dirpath: str, name: str) -> bool:
    if name in ("claimspec.yaml", "claimspec.yml"):
        return True
    if name.endswith((".claims.yaml", ".claims.yml")):
        return True
    return (os.path.basename(dirpath) == "claims"
            and name.endswith((".yaml", ".yml")))


def merge_entries(base: dict, over: dict, *,
                  on_conflict: str = "warn") -> dict:
    """Merge two entries for the same key: claims merge by claim name (the
    overlay wins per claim, new names append); every other field the
    overlay actually states wins, and a field the overlay never mentions
    (identity, in particular, when the overlay is a declared entry that
    never carries one) falls back to the base.

    One named claim cannot honestly mean two things at once, so an
    overlay replacing a same-name claim with a DIFFERENT statement is a
    real conflict the record schema says must surface, never resolve
    quietly. `on_conflict="warn"` (the default) names it; a caller whose
    precedence between the two surfaces is itself the documented
    behavior (a call-site claim overriding a suggestion, say) passes
    `on_conflict="silent"`."""
    out = dict(base)
    for k, v in over.items():
        if k == "claims" and isinstance(v, list) and isinstance(out.get(k), list):
            def cname(c):
                return c.get("name") or c.get("law") or c.get("statement")

            def cstmt(c):
                return c.get("statement") or c.get("law")
            by_name = {cname(c): c for c in out[k]}
            for c in v:
                prior = by_name.get(cname(c))
                if (on_conflict == "warn" and prior is not None
                        and cstmt(prior) and cstmt(c)
                        and cstmt(prior) != cstmt(c)):
                    import warnings
                    warnings.warn(
                        f"mathema: claim {cname(c)!r} is stated two ways "
                        f"across authoring surfaces ({cstmt(prior)!r} vs "
                        f"{cstmt(c)!r}); the overlay's version is used, "
                        f"but one named claim cannot mean two things: "
                        f"resolve it (mathema docsync, or rename one)",
                        stacklevel=2)
                by_name[cname(c)] = c
            out[k] = list(by_name.values())
        else:
            out[k] = v
    return out


# transitional alias: merge_entries was _merge_entries until the 2026-08
# refactor; slated for removal once nothing references the old name.
_merge_entries = merge_entries


def verified_dir(root: str = ".") -> str:
    """The verified layer's directory: `.mathema/verified/`, the layer
    is called what it is."""
    return os.path.join(root, ".mathema", "verified")


def declared_dir(root: str = ".") -> str:
    """The materialized declared layer's directory: `.mathema/declared/`."""
    return os.path.join(root, ".mathema", "declared")


_RECORD_SUFFIX = ".yaml"


def record_file_name(key: str) -> str:
    """Intent:
        The file name of `key`'s record in a store directory (the
        verified or the declared layer): the key with every character
        outside ASCII letters, digits and `_.-~` percent-encoded, then
        `.yaml`. A dotted key keeps its spelling
        (`pkg.mod.fn.yaml`); a tagged key becomes one file directly in
        the store (`lang:src/ema.src#ema` is
        `lang%3Asrc%2Fema.src%23ema.yaml`).
        `record_key` reverses it.
    """
    from urllib.parse import quote
    return quote(key, safe="") + _RECORD_SUFFIX


def record_key(rel_path: str, held: "list | None" = None) -> str:
    """Intent:
        The key of the record file at `rel_path`, relative to its store
        directory: the decoded name of a file `record_file_name` named,
        else the path itself without `.yaml` (the older naming, where
        the key was the file path as it stood and a `/` in it made a
        subdirectory).

    Notes:
        A name is read as encoded when decoding and encoding it again
        gives it back. A name alone cannot tell an older name holding a
        literal `%` and two hex digits (`a%25.yaml` for the key `a%25`)
        from the encoded name of another key (`a%`). `held`, the keys
        the file holds, settles it: when the file holds the undecoded
        name and not the decoded one, the name is the older naming and
        is the key. Without `held` the name is read as encoded.
    """
    from urllib.parse import quote, unquote
    stem = rel_path.replace(os.sep, "/")
    if stem.endswith(_RECORD_SUFFIX):
        stem = stem[:-len(_RECORD_SUFFIX)]
    if "/" in stem:
        return stem
    decoded = unquote(stem)
    if quote(decoded, safe="") != stem:
        return stem
    if held is not None:
        keys = set(held)
        if stem in keys and decoded not in keys:
            return stem
    return decoded


def _record_files(store_dir: str) -> list:
    """Every `.yaml` file under `store_dir`, at any depth, sorted by its
    path relative to the store."""
    if not os.path.isdir(store_dir):
        return []
    found = []
    for dirpath, _dirnames, filenames in os.walk(store_dir):
        for name in filenames:
            if name.endswith(_RECORD_SUFFIX):
                found.append(os.path.join(dirpath, name))
    return sorted(found, key=lambda p: os.path.relpath(p, store_dir))


def _is_current_name(path: str, store_dir: str,
                     held: "list | None" = None) -> bool:
    rel = os.path.relpath(path, store_dir)
    return rel == record_file_name(record_key(rel, held))


def _held_keys(path: str) -> list:
    """Intent:
        The keys the record file at `path` holds, or an empty list when
        it does not read as a record or cannot be read. Only a name
        whose decoded form still holds a `%` can collide with the
        encoded name of another key, so any other file is not opened.
    """
    from urllib.parse import unquote
    stem = os.path.basename(path)
    if stem.endswith(_RECORD_SUFFIX):
        stem = stem[:-len(_RECORD_SUFFIX)]
    if "%" not in unquote(stem):
        return []
    try:
        data, _reason = read_verified_file(path)
    except (OSError, ValueError):
        return []
    return list(data) if isinstance(data, dict) else []


def migrate_record_names(store_dir: str) -> list:
    """Intent:
        Rename every record file in `store_dir` still under the older
        naming to `record_file_name` of its key, and remove the
        subdirectories that leaves empty. A file whose new name is
        already taken stays where it is. Returns the `(old, new)` paths
        renamed.

    Notes:
        Inside a `_run_scope.run_scope()` each rename drops what the run
        kept from both paths, as a write through `atomic_write_text`
        does.
    """
    moved = []
    for path in _record_files(store_dir):
        held = _held_keys(path)
        if _is_current_name(path, store_dir, held):
            continue
        key = record_key(os.path.relpath(path, store_dir), held)
        target = os.path.join(store_dir, record_file_name(key))
        if os.path.exists(target):
            continue
        os.replace(path, target)
        _run_scope.wrote(path)
        _run_scope.wrote(target)
        moved.append((path, target))
    for dirpath, _dirnames, _filenames in os.walk(store_dir,
                                                  topdown=False):
        if dirpath != store_dir and not os.listdir(dirpath):
            os.rmdir(dirpath)
    return moved


#: the store directories (real paths) already migrated in this process
_MIGRATED_STORES: set = set()


def record_path(store_dir: str, key: str) -> str:
    """Intent:
        The path to write `key`'s record to in `store_dir`, after
        renaming the store's older names (`migrate_record_names`, once
        per store per process), so a key's record written before under
        the older naming is the file this path names.
    """
    real = os.path.realpath(store_dir)
    if real not in _MIGRATED_STORES:
        migrate_record_names(store_dir)
        _MIGRATED_STORES.add(real)
    return os.path.join(store_dir, record_file_name(key))


def find_record(store_dir: str, key: str) -> "str | None":
    """Intent:
        The existing record file for `key` in `store_dir`, without
        changing the store: the file `record_file_name` names, else the
        file the older naming gives, else None.
    """
    for path in (os.path.join(store_dir, record_file_name(key)),
                 os.path.join(store_dir, f"{key}{_RECORD_SUFFIX}")):
        if os.path.isfile(path):
            return path
    return None


def load_verified(root: str = ".") -> dict:
    """The verified layer only: machine-written records
    (verified-schema.md) under .mathema/verified/, one file per
    function. This
    is the sole source of the `identity.form` hash `mathema verify` diffs
    the live code against; a declared entry never has one, so it must
    never be consulted here.

    A record file that does not read as a mapping (a merge left
    conflict markers, the file is empty) is left out here and listed
    by `unreadable_verified`.

    Inside a `_run_scope.run_scope()` each record file is read once for
    the run, and every call returns its own copy of what was read."""
    import copy
    shared = _run_scope.kept("verified_file") is not None
    merged: dict = {}
    current: set = set()
    store = verified_dir(root)
    for path, data, _reason in _verified_reads(root):
        named = _is_current_name(path, store, list(data or ()))
        for key, entry in (data or {}).items():
            if key in current and not named:
                continue
            merged[key] = {"entry": copy.deepcopy(entry) if shared else entry,
                           "source": os.path.relpath(path, root)}
            if named:
                current.add(key)
    return merged


def _verified_reads(root: str) -> list:
    """Intent:
        Every verified record file under `root` as `(path, data,
        reason)`, `data` and `reason` as `read_verified_file` gives
        them. Inside a run scope each file is read once and the same
        `data` is returned to every caller, so a caller copies it
        before changing it.
    """
    files_kept = _run_scope.kept("verified_file")
    if files_kept is None:
        return [(path, *read_verified_file(path))
                for path in _verified_files(root)]
    listing = _run_scope.kept("verified_listing")
    if listing is None:
        listing = {}
    where = os.path.abspath(root)
    if where not in listing:
        real_dir = os.path.realpath(verified_dir(root))
        listing[where] = [(path, os.path.join(real_dir,
                                              os.path.basename(path)))
                          for path in _verified_files(root)]
    out = []
    for path, real in listing[where]:
        hit = files_kept.get(real)
        if hit is None:
            hit = files_kept[real] = read_verified_file(path)
        out.append((path, hit[0], hit[1]))
    return out


def _verified_view(root: str = ".") -> dict:
    """Intent:
        The verified store as `load_verified` gives it, for a caller
        that only reads it. Inside a run scope it is built once (again
        after a record is written) and shared, so it must not be
        changed; outside one it is `load_verified(root)`.
    """
    views = _run_scope.kept("verified_view")
    if views is None:
        return load_verified(root)
    where = os.path.abspath(root)
    if where not in views:
        merged: dict = {}
        for path, data, _reason in _verified_reads(root):
            for key, entry in (data or {}).items():
                merged[key] = {"entry": entry,
                               "source": os.path.relpath(path, root)}
        views[where] = merged
    return views[where]


class UnreadableRecord(ValueError):
    """A verified record file exists but does not read as a record, so
    nothing may be written over it until a person repairs it."""


def _verified_files(root: str) -> list:
    """Every record file in the verified layer, under either naming."""
    return _record_files(verified_dir(root))


def _safe_loader():
    """PyYAML's safe loader, its libyaml parser when PyYAML was built
    with it: the same constructor and resolver over a faster parser."""
    import yaml
    return getattr(yaml, "CSafeLoader", yaml.SafeLoader)


_SAFE_LOADER = _safe_loader()

#: parsed YAML files by path, each with the (modification time, size)
#: it was read at, so a file read again unchanged is not parsed again
_PARSED: dict = {}


def _parsed_yaml(path: str, fh=None):
    """Intent:
        The YAML document at `path` (or read from the open `fh`), parsed
        by `_SAFE_LOADER`; a file unchanged since it was last parsed
        (same modification time and size) is not parsed again, and every
        caller gets its own copy.

    Raises:
        OSError: the file cannot be read.
        yaml.YAMLError: the file does not parse.
    """
    import copy

    import yaml
    st = os.stat(path)
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _PARSED.get(path)
    if hit is not None and hit[0] == stamp:
        return copy.deepcopy(hit[1])
    if fh is None:
        with open(path, encoding="utf-8") as own:
            text = own.read()
    else:
        text = fh.read()
    data = _word_keys(yaml.load(text, Loader=_SAFE_LOADER))
    _PARSED[path] = (stamp, data)
    return copy.deepcopy(data)


def read_verified_file(path: str) -> "tuple[dict | None, str | None]":
    """Intent:
        One verified record file as `(data, None)`, or `(None, reason)`
        when it does not read as a record: it does not parse as YAML
        (a merge left conflict markers), it is empty, or its top level
        is not a mapping.
    """
    import copy

    import yaml
    try:
        st = os.stat(path)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as e:
        return None, f"cannot be read ({e.strerror or e})"
    if not text.strip():
        return None, "is empty"
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _PARSED.get(path)
    try:
        if hit is not None and hit[0] == stamp:
            data = copy.deepcopy(hit[1])
        else:
            data = _word_keys(yaml.load(text, Loader=_SAFE_LOADER))
            _PARSED[path] = (stamp, data)
            data = copy.deepcopy(data)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        conflict = ("; it holds merge conflict markers" if "\n<<<<<<< "
                    in "\n" + text else "")
        return None, f"does not parse as YAML{where}{conflict}"
    if data is None:
        return None, "is empty"
    if not isinstance(data, dict):
        return None, "is not a mapping of function keys to records"
    return data, None


def unreadable_verified(root: str = ".") -> dict:
    """Intent:
        Every verified record file that does not read as a record, as
        `{key: {"source": relpath, "reason": text}}`, the key being the
        one the file's name encodes (`record_key`).
    """
    out: dict = {}
    store = verified_dir(root)
    for path, _data, reason in _verified_reads(root):
        if reason is not None:
            key = record_key(os.path.relpath(path, store))
            out[key] = {"source": os.path.relpath(path, root),
                        "reason": reason}
    return out


class ClaimsFileError(ValueError):
    """A claims file whose shape mathema cannot read: the message names
    the file, the function key and the field at fault."""


_CLAIM_FIELDS = ("name", "statement", "law", "route", "tolerance", "domain",
                 "grammar", "funcs", "pseudo_infinity", "meta", "authored",
                 "source", "family", "note", "versions", "trials")
_ENTRY_FIELDS = ("claims", "defines", "intent", "grammar", "meta", "references",
                 "pseudo_infinity", "runtime_types")


_ENTRY_ANNOTATIONS = ("an entry's annotations go in `meta:` (structured "
                      "data, tags as `meta: {concepts: [...]}`) or "
                      "`references:` (links); free text goes on a claim "
                      "as `note:`")
_CLAIM_ANNOTATIONS = ("a claim's annotations go in `note:` (free text) or "
                      "`meta:` (structured data); links go in the entry's "
                      "`references:` and tags in the entry's "
                      "`meta: {concepts: [...]}`")


def _misspelling(field_name: str, known: tuple) -> "str | None":
    """Intent:
        The known field an unknown one is a near miss of, or None when
        it is not close to any.
    """
    import difflib
    if field_name in known:
        return None
    close = difflib.get_close_matches(field_name, known, n=1, cutoff=0.8)
    return close[0] if close else None


def _domain_problem(bound) -> "str | None":
    """Intent:
        Why one claims-file domain bound does not read, or None when it
        does: `[lo, hi]`, `{lo, hi, closed_lo, closed_hi}`, `{set: [...]}`,
        a stored `Domain` mapping, or the type names `Z` and `N`. An
        interval needs real endpoints, neither NaN, with lo <= hi.
    """
    import math
    if isinstance(bound, str):
        return None if bound in ("Z", "N") else (
            f"{bound!r} is not a bound (use [lo, hi], "
            f"{{lo: .., hi: ..}}, {{set: [...]}}, Z or N)")
    if isinstance(bound, list):
        if len(bound) != 2:
            return f"{bound!r} is not a [lo, hi] pair"
        ends = bound
    elif isinstance(bound, dict):
        if "base_type" in bound or "set" in bound:
            from .domain import domain_bound_from_json
            try:
                domain_bound_from_json(bound)
            except (KeyError, TypeError, ValueError) as e:
                return f"{bound!r} does not read ({e})"
            return None
        if "lo" not in bound or "hi" not in bound:
            return f"{bound!r} needs both lo and hi"
        ends = [bound["lo"], bound["hi"]]
    else:
        return f"{bound!r} is not a bound"
    try:
        lo, hi = (complex(e) if isinstance(e, str) and "j" in e.lower()
                  else float(e) for e in ends)
    except (TypeError, ValueError):
        return f"{bound!r} has an endpoint that is not a number"
    if isinstance(lo, complex) or isinstance(hi, complex):
        return None
    if math.isnan(lo) or math.isnan(hi):
        return f"{bound!r} has a NaN endpoint"
    if lo > hi:
        return f"{bound!r} is inverted (lo > hi)"
    return None


def _auto_name_of(statement: str) -> "str | None":
    """Intent:
        The name an unnamed claim with this statement takes, or None
        when the statement does not read as a claim (its own refusal
        is reported where the claim is built).
    """
    from .conjecture import InvalidConjecture, claim as _claim
    try:
        return _claim(statement).name
    except (InvalidConjecture, ValueError):
        return None


_FILE_FIELDS = ("grammar", "compendium", "versions", "aliases")


def _library_fields_problem(data: dict) -> "tuple[str, str] | None":
    """Intent:
        Why a claims file's `compendium`, `versions` or `aliases` field
        does not read, as `(field, problem)`, or None when each is
        absent or well formed. `compendium` names the library the
        file's claims are about; `versions` is the library version
        range the claims apply to (`"*"`, `">=X"` or `">=X,<Y"`);
        `aliases` lists the library's other names (a distribution name,
        a key prefix), and no two keys may name one function through
        them. Both need a `compendium` beside them.
    """
    from .compendium import valid_version_range
    lib = data.get("compendium")
    if "compendium" in data and (not isinstance(lib, str) or not lib.strip()
                                 or any(ch.isspace() for ch in lib.strip())):
        return ("compendium", f"must name the library the claims are "
                              f"about (compendium: numpy), not {lib!r}")
    if "versions" in data:
        versions = data.get("versions")
        if "compendium" not in data:
            return ("versions", "a version range needs `compendium:` "
                                "naming the library it ranges over")
        if not isinstance(versions, str) \
                or not valid_version_range(versions):
            return ("versions", f"{versions!r} is not a version range "
                                f"(use \"*\", \">=X\" or \">=X,<Y\")")
        from .compendium import empty_version_range
        if empty_version_range(versions):
            return ("versions", f"{versions!r} admits no version: its upper "
                                f"bound is at or below its lower bound")
    if "aliases" in data:
        aliases = data.get("aliases")
        if "compendium" not in data:
            return ("aliases", "aliases need `compendium:` naming the "
                               "library they are other names for")
        if not isinstance(aliases, list) or not all(
                isinstance(a, str) and a.strip()
                and not any(ch.isspace() for ch in a) for a in aliases):
            return ("aliases", f"must be a list of the library's other "
                               f"names (aliases: [PyYAML]), not {aliases!r}")
        from .compendium import alias_key
        seen: dict = {}
        for key in data:
            if key in _FILE_FIELDS:
                continue
            canonical = alias_key(key, str(lib), aliases)
            if canonical in seen:
                return (key, f"names the same function as "
                             f"{seen[canonical]!r} ({canonical})")
            seen[canonical] = key
    return None


def validate_claims_file(data, rel_path: str) -> None:
    """Intent:
        Check one parsed claims file's shape, and normalize a tolerance
        written as numeric text (YAML reads `1e-6` as a string) to its
        number. The shape: a mapping of function keys (plus the optional
        file-level `grammar`, and `compendium` and `versions` on a file
        of claims about a library's functions) to entries; an entry is
        a mapping whose
        `claims` is a list of mappings; each claim states its law as
        text under `statement` (or `law`), names it at most once per
        key, and gives a readable `domain` and a non-negative
        `tolerance` (a number, or one kind with an optional floor,
        `_tolerance.read_tolerance`, written back in its record order)
        when it gives them. A field mathema does not read
        is refused: a near miss of a known one names that field, and
        any other names the fields that hold annotations.

    Raises:
        ClaimsFileError: the first shape problem, naming the file, the
            key and the claim.
    """
    import math

    def fail(where: str, problem: str):
        raise ClaimsFileError(f"{rel_path}: {where}: {problem}")

    if not isinstance(data, dict):
        raise ClaimsFileError(
            f"{rel_path}: the top level is a {type(data).__name__}, not a "
            f"mapping of function keys to entries")
    problem = _library_fields_problem(data)
    if problem:
        fail(*problem)
    for key, entry in data.items():
        if key in _FILE_FIELDS:
            continue
        if entry is None:
            continue
        if not isinstance(entry, dict):
            fail(key, f"the entry is a {type(entry).__name__}, not a "
                      f"mapping (expected `claims:` and the like under it)")
        for field_name in entry:
            if field_name in _ENTRY_FIELDS:
                continue
            near = _misspelling(str(field_name), _ENTRY_FIELDS)
            if near:
                fail(key, f"unknown field {field_name!r} (did you mean "
                          f"{near!r}?)")
            fail(key, f"unknown field {field_name!r}; "
                      f"{_ENTRY_ANNOTATIONS}")
        problem = _pseudo_infinity_problem(entry.get("pseudo_infinity"))
        if problem:
            fail(key, f"`pseudo_infinity`: {problem}")
        problem = _runtime_types_problem(entry.get("runtime_types"))
        if problem:
            fail(key, f"`runtime_types`: {problem}")
        problem = _defines_problem(key, entry.get("defines"))
        if problem:
            fail(key, f"`defines`: {problem}")
        claims = entry.get("claims")
        if claims is None:
            continue
        if not isinstance(claims, list):
            fail(key, f"`claims` is a {type(claims).__name__}, not a list")
        from .policy import contradicting_policies
        clash = contradicting_policies(
            [c.get("statement") for c in claims if isinstance(c, dict)])
        if clash:
            fail(key, clash)
        seen: set = set()
        for i, c in enumerate(claims, 1):
            if not isinstance(c, dict):
                fail(key, f"claim {i} is a {type(c).__name__}, not a mapping "
                          f"(write it as `- statement: ...`)")
            label = f"claim {c.get('name')!r}" if c.get("name") \
                else f"claim {i}"
            for field_name in c:
                if field_name in _CLAIM_FIELDS:
                    continue
                near = _misspelling(str(field_name), _CLAIM_FIELDS)
                if near:
                    fail(key, f"{label}: unknown field {field_name!r} (did "
                              f"you mean {near!r}?)")
                fail(key, f"{label}: unknown field {field_name!r}; "
                          f"{_CLAIM_ANNOTATIONS}")
            text = c.get("statement", c.get("law"))
            if text is None:
                fail(key, f"{label} has no `statement`")
            if not isinstance(text, str) or not text.strip():
                fail(key, f"{label}: `statement` must be the claim's text, "
                          f"not {text!r}")
            premise_problem = _policy_premise_problem(text)
            if premise_problem:
                fail(key, f"{label}: {premise_problem}")
            name = c.get("name")
            if name is not None:
                if not isinstance(name, str) or not name.strip():
                    fail(key, f"claim {i}: `name` must be text, not {name!r}")
                if name in seen:
                    fail(key, f"claim name {name!r} is used twice; each "
                              f"claim under one key needs its own name")
                seen.add(name)
            else:
                auto = _auto_name_of(text)
                if auto is not None and auto in seen:
                    fail(key, f"{label} takes the name {auto!r}, which "
                              f"another claim under this key already has; "
                              f"give it an explicit `name:`")
                if auto is not None:
                    seen.add(auto)
            tol = c.get("tolerance")
            if isinstance(tol, dict):
                from ._tolerance import read_tolerance
                try:
                    c["tolerance"] = read_tolerance(tol).written()
                except ValueError as e:
                    fail(key, f"{label}: `tolerance`: {e}")
            elif tol is not None:
                try:
                    value = float(tol)
                except (TypeError, ValueError):
                    value = float("nan")
                if isinstance(tol, bool) or math.isnan(value) or value < 0:
                    fail(key, f"{label}: `tolerance` must be a non-negative "
                              f"number, not {tol!r}")
                if isinstance(tol, str):
                    c["tolerance"] = value
            problem = _pseudo_infinity_problem(c.get("pseudo_infinity"))
            if problem:
                fail(key, f"{label}: `pseudo_infinity`: {problem}")
            trials = c.get("trials")
            if trials is not None and (isinstance(trials, bool)
                                       or not isinstance(trials, int)
                                       or trials < 1):
                fail(key, f"{label}: `trials` must be a positive whole "
                          f"number, not {trials!r}")
            if "versions" in c:
                from .compendium import valid_version_range
                row_range = c.get("versions")
                if "compendium" not in data:
                    fail(key, f"{label}: `versions` ranges a library "
                              f"row, and needs `compendium:` naming the "
                              f"library")
                if not isinstance(row_range, str) \
                        or not valid_version_range(row_range):
                    fail(key, f"{label}: `versions`: {row_range!r} is not "
                              f"a version range (use \"*\", \">=X\" or "
                              f"\">=X,<Y\")")
            domain = c.get("domain")
            if domain is not None:
                if not isinstance(domain, dict):
                    fail(key, f"{label}: `domain` must map each parameter "
                              f"to its bound, not {domain!r}")
                for param, bound in domain.items():
                    problem = _domain_problem(bound)
                    if problem:
                        fail(key, f"{label}: `domain` for {param}: {problem}")


def _policy_premise_problem(text: str) -> "str | None":
    """Intent:
        Why a policy claim's premise is refused, as `claim()` refuses it
        (`conjecture._premise_in_the_grammar`), or None when the
        statement is no policy claim or its premise is in the grammar.
    """
    from .conjecture import InvalidConjecture, _premise_in_the_grammar
    from .policy import parse_policy
    try:
        stated = parse_policy(text)
    except Exception:
        return None
    if stated is None or not stated.premise:
        return None
    try:
        _premise_in_the_grammar(stated.premise, text)
    except InvalidConjecture as e:
        return str(e)
    return None


def _defines_problem(key: str, value) -> "str | None":
    """Intent:
        Why a claims-file entry's `defines:` is refused, in the words the
        refusal prints, or None when it is absent or a list of
        definition rows (`missing := {null, nan}`, or a record of one
        under `definition:`) whose spellings the key's runtime type can
        realise.
    """
    if value is None:
        return None
    if not isinstance(value, list):
        return (f"a {type(value).__name__}, not a list of definition rows "
                f"(`- \"missing := {{null, nan}}\"`)")
    from .grammar import InvalidDefinition, parse_definition
    from .runtime_types import adapter, spellings
    found = adapter(str(key))
    holes: list = []
    for row in value:
        text = row.get("definition") if isinstance(row, dict) else row
        if not isinstance(text, str):
            return (f"{row!r} is not a definition row; write it as text, "
                    f"`- \"missing := {{null, nan}}\"`")
        try:
            word, members, extends = parse_definition(text)
        except InvalidDefinition as e:
            return str(e)
        if found is not None:
            known = spellings(found)
            for spelling in members:
                if spelling not in known:
                    return (f"{found.name} has no spelling {spelling!r}; its "
                            f"spellings are {', '.join(sorted(known)) or 'none'}")
            if word == "missing":
                if extends:
                    holes += [m for m in getattr(found, "MISSING_MEMBERS", ())
                              if m not in holes]
                holes += [m for m in members if m not in holes]
    if found is not None:
        # one value may be both the absence and a hole member (its
        # position decides which it is), never two different hole members
        clash = _same_value_twice(holes, spellings(found))
        if clash is not None:
            first, second, shown = clash
            return (f"{found.name} names one value, {shown}, as two hole "
                    f"members, {first} and {second}")
    return None


def _same_value_twice(words: list, known: dict) -> "tuple | None":
    """Intent:
        The first two of `words` whose realised values are the same value
        (by identity, or both NaN, or equal), with that value's repr, or
        None when every word realises a different value.
    """
    seen: list = []
    for word in words:
        realise = known.get(word, (None, None))[0]
        if realise is None:
            continue
        try:
            value = realise()
        except Exception:
            continue
        for other, earlier in seen:
            try:
                same = (value is earlier
                        or (isinstance(value, float) and isinstance(earlier, float)
                            and value != value and earlier != earlier)
                        or bool(value == earlier))
            except Exception:
                same = False
            if same:
                return other, word, repr(value)
        seen.append((word, value))
    return None


def _runtime_types_problem(value) -> "str | None":
    """Intent:
        Why a claims-file entry's `runtime_types` value is refused, in
        the words the refusal prints, or None when it is absent or a
        mapping of parameter names to runtime type names mathema knows
        (`{returns: pandas.Series}`).
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        return (f"a {type(value).__name__}, not a mapping of parameter "
                f"names to runtime types (`{{returns: pandas.Series}}`)")
    from .runtime_types import adapters
    known = list(adapters())
    for param, name in value.items():
        if not isinstance(param, str) or not isinstance(name, str):
            return (f"{param!r}: {name!r} is not a parameter name mapped "
                    f"to a runtime type name")
        if name not in known:
            near = _misspelling(name, tuple(known))
            return (f"{param}: unknown runtime type {name!r}"
                    + (f" (did you mean {near!r}?)" if near else "")
                    + f"; known: {', '.join(known)}")
    return None


def _pseudo_infinity_problem(value) -> "str | None":
    """Intent:
        Why a claims-file `pseudo_infinity` value is refused, in the
        words a bad `let |inf| be` gets, or None when it is absent or
        a finite positive magnitude.
    """
    if value is None:
        return None
    from .domain import InvalidDomain
    from .records import _checked_magnitude
    try:
        _checked_magnitude(value)
    except InvalidDomain as e:
        return str(e)
    return None


def _bundled_compendium_dir() -> str:
    """The directory of the compendium files mathema ships."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "compendium")


def claims_file_paths(root: str = ".", *,
                      exclude: "tuple[str, ...]" = ()) -> list:
    """Intent:
        Every claims file under `root` (`*.claims.yaml`,
        `claims/*.yaml`, `claimspec.yaml`), shallow first and then by
        path, skipping the directories in `_SKIP_DIRS` and any
        directory in `exclude` (compared by real path).

    Notes:
        Inside a run scope the tree is walked once per `root` and
        `exclude` for the run.
    """
    skip = frozenset(os.path.realpath(d) for d in exclude)
    kept = _run_scope.kept("claims_paths")
    if kept is not None:
        hit = kept.get((os.path.abspath(root), skip))
        if hit is not None:
            return list(hit)
    files: list[tuple[int, str]] = []
    # the walk does not descend into a symbolic link, so the real path of
    # a directory it enters is its parent's real path joined with its name
    real_of = {root: os.path.realpath(root)}
    for dirpath, dirnames, filenames in os.walk(root):
        real = real_of.pop(dirpath, None) or os.path.realpath(dirpath)
        keep = []
        for d in dirnames:
            if d in _SKIP_DIRS:
                continue
            sub = os.path.join(real, d)
            if sub in skip:
                continue
            keep.append(d)
            real_of[os.path.join(dirpath, d)] = sub
        dirnames[:] = keep
        for name in sorted(filenames):
            if _is_claim_file(dirpath, name):
                rel = os.path.relpath(dirpath, root)
                depth = 0 if rel == "." else len(rel.split(os.sep))
                files.append((depth, os.path.join(dirpath, name)))
    found = [path for _, path in sorted(files)]
    if kept is not None:
        kept[(os.path.abspath(root), skip)] = tuple(found)
    return found


def read_claims_file(path: str, rel_path: str) -> "dict | None":
    """Intent:
        One claims file parsed and shape-checked, or None when it is
        empty.

    Raises:
        ClaimsFileError: malformed YAML or a shape problem, naming the
            file.

    Notes:
        Inside a run scope a file that read and checked cleanly, and is
        unchanged since (same modification time and size), is not
        checked again; each call gets its own copy.
    """
    import copy

    import yaml
    kept = _run_scope.kept("claims_valid")
    stamp = None
    if kept is not None:
        try:
            st = os.stat(path)
        except OSError:
            st = None
        if st is not None:
            stamp = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
            if stamp in kept:
                return copy.deepcopy(kept[stamp])
    try:
        data = _parsed_yaml(path)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        raise ClaimsFileError(f"{rel_path}: malformed YAML{where}") from None
    if data is None:
        if stamp is not None:
            kept[stamp] = None
        return None
    validate_claims_file(data, rel_path)
    if stamp is not None:
        kept[stamp] = copy.deepcopy(data)
    return data


def claim_statement_line(path: str, key: str, name: str) -> "int | None":
    """Intent:
        The 1-based line of the statement of claim `name` under `key`
        in the claims file or verified record at `path` (the
        `{key: {claims: [{name, statement}, ...]}}` shape both share),
        or None when the file does not read or holds no such claim.
    """
    import yaml
    try:
        with open(path, encoding="utf-8") as fh:
            node = yaml.compose(fh, Loader=yaml.SafeLoader)
    except (OSError, yaml.YAMLError, UnicodeDecodeError):
        return None

    def value(mapping, word):
        if not isinstance(mapping, yaml.MappingNode):
            return None
        for k, v in mapping.value:
            if getattr(k, "value", None) == word:
                return v
        return None

    claims = value(value(node, key), "claims")
    if not isinstance(claims, yaml.SequenceNode):
        return None
    for row in claims.value:
        named = value(row, "name")
        if getattr(named, "value", None) != name:
            continue
        stated = value(row, "statement") or value(row, "law") or named
        return stated.start_mark.line + 1
    return None


def stamp_library_rows(data: dict, tag: str) -> None:
    """Intent:
        Mark every claim row of a library claims file (one declaring
        `compendium:`) as compendium testimony: its authoring surface
        is `compendium` and its meta names the library and version it
        was stated for (`mathema.compendium: compendium:numpy-2.2`).
        A row that states either itself keeps its own.
    """
    for key, entry in data.items():
        if key in _FILE_FIELDS or not isinstance(entry, dict):
            continue
        for c in entry.get("claims") or []:
            c.setdefault("source", "compendium")
            meta = dict(c.get("meta") or {})
            meta.setdefault("mathema.compendium", tag)
            c["meta"] = meta


def load_declared(root: str = ".") -> dict:
    """The declared layer only: human-authored claim intent
    (declared-schema.md), *.claims.yaml, claims/*.yaml, claimspec.yaml,
    anywhere in the tree, shallow to deep, merged by claim name across
    files sharing a key (deeper file wins per claim; a file-level
    `grammar` key sets that file's default dialect). Never carries
    `identity`: a hash is a fact about checked code, not something anyone
    declares ahead of running it.

    `.mathema/` is skipped deliberately: `.mathema/declared/` is the
    materialized VIEW of the merged surfaces (docsync's output for
    people and agents), and reading it back in would make every claim
    exist in two authoritative places at once. The authoring surfaces
    are the only input.

    A file declaring `compendium: <library>` holds claims about that
    library's functions: its rows are stamped as compendium testimony
    (`stamp_library_rows`), and the whole file is left out when the
    library is not importable or its installed version is outside the
    file's `versions` range, or when the library is the project's own
    package (`compendium.names_own_package`), whose claims the project
    states as its own. A library key's entry is the one the library
    loader reads (`compendium.load_library_claims`: the bundled rows with
    the project's merged over them by row name), with any row an
    ordinary claims file states for it beside them. The bundled compendium directory is never read
    as part of a project tree; `compendium.load_library_claims` reads
    it."""
    from .compendium import (applicable_tag, mark_row_versions,
                             names_own_package, pop_library_fields)
    merged: dict = {}
    library_keys: set = set()
    # shallow first, deep last, so the deeper file wins
    for path in claims_file_paths(root, exclude=(_bundled_compendium_dir(),)):
        rel_path = os.path.relpath(path, root)
        data = read_claims_file(path, rel_path)
        if data is None:
            continue
        file_grammar = data.pop("grammar", None)
        library, versions, aliases = pop_library_fields(data)
        if library is not None:
            tag = applicable_tag(library, versions, aliases)
            if tag is None or names_own_package(library, root):
                continue
            stamp_library_rows(data, tag)
            mark_row_versions(data, library, aliases)
        for key, entry in data.items():
            if entry is None:
                continue
            entry.pop("identity", None)    # a declared file never states one
            if file_grammar:
                entry.setdefault("grammar", file_grammar)
            prev = merged.get(key)
            if prev is not None:
                entry = merge_entries(prev["entry"], entry)
            merged[key] = {"entry": entry, "source": os.path.relpath(path, root)}
            if library is not None:
                library_keys.add(key)
    if library_keys:
        # a library key reads as the library loader reads it: the
        # bundled rows with the project's merged over them by name, and
        # any row an ordinary claims file states for the key beside them
        from .compendium import load_library_claims
        library_claims = load_library_claims(root)
        for key in library_keys:
            info = library_claims.get(key)
            if info is None:
                continue
            rows = list(info["entry"].get("claims") or [])
            names = {r.get("name") for r in rows if isinstance(r, dict)}
            rows += [r for r in merged[key]["entry"].get("claims") or []
                     if isinstance(r, dict) and r.get("name") not in names]
            merged[key] = {"entry": {**merged[key]["entry"],
                                     **info["entry"], "claims": rows},
                           "source": merged[key]["source"]}
    return merged


def foreign_grammar_files(root: str = ".") -> list:
    """Intent:
        The claims files under `root` whose every claim is written in a
        grammar this checker does not adjudicate, as
        `(relative path, grammars, claim count)`, each claim's grammar
        being its own, else its entry's, else its file's.

    Notes:
        A `mathema/<dialect>` grammar is adjudicated here; a file that
        cannot be read, or holds no claims, is not listed.
    """
    from .conjecture import GRAMMAR

    def adjudicated(grammar: str) -> bool:
        return grammar == GRAMMAR or grammar.startswith(GRAMMAR + "/")

    out = []
    for path in claims_file_paths(root, exclude=(_bundled_compendium_dir(),)):
        rel_path = os.path.relpath(path, root)
        try:
            data = read_claims_file(path, rel_path)
        except Exception:
            continue
        if not data:
            continue
        file_grammar = data.get("grammar") or GRAMMAR
        grammars: list = []
        for key, entry in data.items():
            if key in _FILE_FIELDS or not isinstance(entry, dict):
                continue
            entry_grammar = entry.get("grammar") or file_grammar
            grammars += [str(c.get("grammar") or entry_grammar)
                         for c in entry.get("claims") or []
                         if isinstance(c, dict)]
        if grammars and not any(adjudicated(g) for g in grammars):
            out.append((rel_path, sorted(set(grammars)), len(grammars)))
    return out


def foreign_grammar_warnings(root: str = ".") -> list:
    """Intent:
        One warning line per claims file written wholly in a grammar
        this checker does not adjudicate (`foreign_grammar_files`),
        naming the file and the grammar and saying that mathema's claim
        language is the default when `grammar:` is omitted.
    """
    lines = []
    for rel_path, grammars, count in foreign_grammar_files(root):
        named = ", ".join(repr(g) for g in grammars)
        noun = "grammar" if len(grammars) == 1 else "grammars"
        lines.append(
            f"warning: all {count} claim(s) in {rel_path} use {noun} "
            f"{named}, which mathema does not check; mathema's "
            f"claim language is the default, so omit `grammar:` to have "
            f"them checked here")
    return lines


def load_specs(root: str = ".") -> dict:
    """A combined, display-only view of the whole store, for `mathema
    status` and human introspection: {key: {"entry", "source", "layer"}},
    with `layer` naming whichever side last touched that key's display
    fields. Do not use this to decide what to adjudicate or whether code
    changed; those must read load_declared()'s claims and
    load_verified()'s identity.form directly, so a declared entry can
    never stand in for a verified one."""
    verified = load_verified(root)
    declared = load_declared(root)
    merged: dict = {}
    for key, info in verified.items():
        merged[key] = {"entry": info["entry"], "source": info["source"],
                       "layer": "machine"}
    for key, info in declared.items():
        entry = info["entry"]
        prev = merged.get(key)
        if prev is not None:
            entry = merge_entries(prev["entry"], entry)
        merged[key] = {"entry": entry, "source": info["source"], "layer": "human"}
    return merged


def load_claims(path: str) -> dict:
    """Parse a claims file (the authoring shape: declared-schema.md) into
    {key: [Conjecture, ...]}, ready for
    check_conjectures()/mathema.check(fn, claims=...).

    Each claim entry gives its law under `statement` (the spec's field
    name; `law` accepted as a synonym), and may set `name`, `route`
    (default "probe"; "derive" asks for a symbolic proof), `grammar`
    (defaulting to the entry's or file's grammar), and `domain`
    ({param: [lo, hi]} bounds the claim is asserted over).
    """
    import yaml


    with open(path) as fh:
        data = yaml.load(fh, Loader=_SAFE_LOADER) or {}
    if not isinstance(data, dict):
        return {}
    from .compendium import pop_library_fields
    file_grammar = data.pop("grammar", "mathema")
    pop_library_fields(data)
    out: dict = {}
    for key, entry in data.items():
        out[key] = entry_claims(entry, default_grammar=file_grammar)
    return out


def entry_claims(entry: dict, default_grammar: str = "mathema") -> list:
    """Turn one spec entry's declared claims into Conjectures. Rows with a
    `verdict` are records of past adjudication, not declarations, and are
    skipped."""
    claims = []
    for c in entry.get("claims") or []:
        law = c.get("statement") or c.get("law")
        if not law or "verdict" in c:
            continue
        claims.append(_declared_conjecture(
            c, entry.get("grammar", default_grammar)))
    return claims


def attach_recorded_pins(conjectures: list, verified_entry: dict | None) -> None:
    """Intent:
        Wire each declared claim's recorded counterexample (the
        structured `mathema.counterexample_args` a past falsification
        stored) into `Conjecture.pins`, so re-adjudication replays the
        exact point that broke it before any fresh sampling, the bug
        path's contract: the old counterexample becomes a claim that
        must now pass.
    """
    if not verified_entry:
        return
    stored = {}
    for c in verified_entry.get("claims") or []:
        args = (c.get("meta") or {}).get("mathema.counterexample_args")
        if c.get("name") and args:
            stored[c["name"]] = args
    for cj in conjectures:
        args = stored.get(cj.name)
        if args:
            cj.pins = list(cj.pins or []) + [{"args": args}]


def _chain_text(cj) -> str:
    """A chained comparison as one statement (`0 <= f(x) < 1`).
    `statement_text` renders a single relation, so a chain stored
    through it keeps only its first link and the record states a
    strictly weaker claim than the author wrote."""
    text = str(cj.links[0][0])
    for _lhs, relation, rhs in cj.links:
        text += f" {relation} {rhs}"
    return text


def _let_sections(cj) -> list:
    """The `let` bindings a statement has to carry to survive reparsing:
    a function bound to a dotted path, and a free variable's own bound.
    A free variable is not a parameter, and nothing else in the declared
    shape records that it is one; its domain entry alone reads as a
    parameter's and is then rejected as not matching the signature."""
    sections = []
    for name, ref in (cj.funcs or {}).items():
        # a live callable has no text spelling; declare()'s own `funcs`
        # field recovers its dotted path, and a self-placeholder
        # (`{"g": "g"}`) is an unresolved reference, not a binding
        if isinstance(ref, str) and ref != name:
            sections.append(f"let {name} = {ref}")
    for name in sorted(cj.free_vars or ()):
        bound = (cj.domain or {}).get(name)
        if bound is not None:
            sections.append(f"let {name} be {_render_constant(bound, False, True)}")
    for name, value in sorted((getattr(cj, "param_pins", None) or {}).items()):
        sections.append(f"let {name} be {value!r}")
    return sections

def callable_ref(fn) -> "str | None":
    """Intent:
        The dotted `module.qualname` path naming a live callable, when
        that path resolves, among the modules already loaded, back to
        this very object. None for a callable no path names: a lambda, a
        nested function, or a wrapper whose copied name resolves to
        the function it wraps rather than to itself.

    Notes:
        Resolution reads `sys.modules` only and never imports, so asking
        has no side effects. A function defined in `__main__` gets no
        path: `__main__` is a different module in every later process,
        so the path would not name the same function there.
    """
    import sys

    mod = getattr(fn, "__module__", None)
    qual = getattr(fn, "__qualname__", "")
    if not mod or not qual or "<" in qual or mod == "__main__":
        return None
    obj = sys.modules.get(mod)
    for part in qual.split("."):
        obj = getattr(obj, part, None) if obj is not None else None
    return f"{mod}.{qual}" if obj is fn else None


def _claim_variable_names(cj) -> "set | None":
    """Intent:
        The variable names a claim's relation reads (every name outside
        a call's function position, the math constants aside), or None
        when some part of it does not read as an expression.
    """
    import ast as _ast

    from ._math_vocab import MATH_CONSTANTS
    from .grammar import normalize
    # a raises claim's right side names an exception type
    texts = [cj.lhs] if cj.relation == "raises" else [cj.lhs, cj.rhs]
    for lhs, _rel, rhs in cj.links or ():
        texts += [lhs, rhs]
    names: set = set()
    for text in texts:
        if not text or not str(text).strip():
            continue
        try:
            tree = _ast.parse(normalize(str(text)), mode="eval")
        except (SyntaxError, ValueError):
            return None
        called = {id(node.func) for node in _ast.walk(tree)
                  if isinstance(node, _ast.Call)}
        names |= {node.id for node in _ast.walk(tree)
                  if isinstance(node, _ast.Name) and id(node) not in called}
    return names - set(MATH_CONSTANTS) - {"eps", "epsilon", "ε"}


def pseudo_infinity_bounds_something(cj) -> bool:
    """Intent:
        Whether a claim's authored `let |inf| be` can bound anything: some
        name the relation reads is unbounded in its declared domain,
        or has no declared domain at all. False only when the claim
        has no binding, or every name it reads is provably bounded, so
        an inert binding leaves the claim's text and identity (P8);
        anything unreadable keeps the binding.
    """
    if getattr(cj, "pseudo_infinity", None) is None:
        return False
    names = _claim_variable_names(cj)
    if names is None:
        return True
    from .domain import unbounded_directions
    return bool(unbounded_directions(sorted(names), cj.domain or {},
                                     unsure_unbounded=True))


def declare(cj) -> dict:
    """The inverse of entry_claims()'s per-claim parsing: one Conjecture
    back to declared-schema.md's claim-dict shape. This is the seam every
    claim-authoring surface funnels through before merging or
    verification, a YAML file already produces this shape directly, but a
    decorator or a docstring block, once either exists, must land here
    too, so `load_declared()`'s merge-by-name and claims_fingerprint()'s
    comparison never need to know which surface a claim came from. Also
    used for claims passed in-process (mathema.write_spec(fn, claims=[...])),
    so their fingerprint matches what an equivalent claims.yaml would
    produce."""
    from .grammar import domain_bound_to_json

    # Every section the statement does not carry is a section the round
    # trip loses, because `entry_claims` rebuilds the claim by reparsing
    # this text. `statement_text` renders only `lhs <rel> rhs`, and four
    # real losses came from that: an `assuming` premise (a conditional
    # claim came back unconditional and was refuted from a point it
    # never covered), a `let g = <path>` binding (a statement referring
    # to a `g` it never introduces), a `let c be [...]` free variable
    # (its bound lost, so probing sampled +-1e6 and falsified out of
    # domain), and the second half of a chained comparison
    # (`0 <= f(x) < 1` stored as `0 <= f(x)`, so the record proved a
    # weaker claim than the one written).
    #
    # The quantifier deliberately stays out: `domain` already carries it
    # losslessly and in its own shape, and rendering it here would both
    # duplicate it and re-type it on reparse.
    statement = _chain_text(cj) if cj.links else statement_text(
        cj.relation, cj.lhs, cj.rhs)
    from .grammar import display_norm_bars, norm_bars_written
    with_bars = norm_bars_written(getattr(cj, "raw", ""))
    if with_bars:
        # a norm the author wrote with double bars is stored with them,
        # so the claim read back keeps the spelling it was written in
        statement = display_norm_bars(statement)
    if getattr(cj, "negated", False) and not statement.startswith("not "):
        statement = f"not {statement}"
    if getattr(cj, "outcome", ""):
        statement = f"{statement} => {cj.outcome}"
    premise = display_norm_bars(cj.assuming) if with_bars else cj.assuming
    sections = ([premise] if premise else []) + _let_sections(cj)
    if sections:
        statement = ", ".join(sections + [statement])
    out = {"name": cj.name, "statement": statement, "route": cj.route,
          "grammar": cj.grammar}
    if cj.source and cj.source not in ("user", "declared", "the author"):
        # provenance survives the round trip: a suggestion stays a
        # suggestion through every merge, never silently promoted to
        # an authored claim
        out["source"] = cj.source
    if cj.domain:
        out["domain"] = {p: domain_bound_to_json(b) for p, b in cj.domain.items()}
    if cj.tolerance is not None:
        from ._tolerance import written_tolerance
        out["tolerance"] = written_tolerance(cj.tolerance)
    if getattr(cj, "trials", None) is not None:
        out["trials"] = cj.trials
    if getattr(cj, "meta", None):
        out["meta"] = dict(cj.meta)
    if pseudo_infinity_bounds_something(cj):
        # the operational infinity magnitude, emitted only when the
        # author set it and it can bound an unbounded direction (P8);
        # applied symmetrically
        _, hi = pseudo_infinity_range(cj.pseudo_infinity)
        out["pseudo_infinity"] = hi
    if cj.funcs:
        # only a dotted "module.qualname" reference survives this round
        # trip. A live callable serializes as its own dotted reference
        # when it has an importable one (a module-level function); a
        # callable with no such path (a nested def, a lambda) makes the
        # whole map unserializable, and it is dropped, never a partial
        # map that would silently rebind a subset of the claim's names.
        refs: dict = {}
        for name, v in cj.funcs.items():
            ref = v if isinstance(v, str) else callable_ref(v)
            if ref is None:
                refs = {}
                break
            refs[name] = ref
        if refs:
            out["funcs"] = refs
    return out


# A bare identifier, scanned directly out of cj.lhs/cj.rhs's raw source
# text rather than a parsed sympy expression; render_claim_text needs
# the candidate name set before it decides whether to call
# render_law_expr at all, so a lightweight regex pass is simpler than
# parsing twice.
_IDENTIFIER = re.compile(r"[^\W\d]\w*")


def _ordered_real_param_names(cj, excluded: set) -> list:
    """Every real parameter name `cj` mentions, in first-occurrence
    order (`cj.lhs` then `cj.rhs`, via `re.findall` which already
    preserves match order, never coerced through a `set`), with
    `cj.domain`'s own remaining keys (already-deterministic dict order,
    for a declared-but-unused-in-text domain) appended after any not
    already found in the text. Both auto-let mechanisms below (a Greek-
    word exact match, the long-name pool) depend on this order being
    identical every time the same claim is rendered, in any process."""
    from ._scan import blank_strings

    seen: list = []
    # the right-hand side of `raises(...)` names an exception, and a
    # membership's names a domain: neither holds a parameter
    sides = (cj.lhs,) if (cj.relation == "raises"
                          or getattr(cj, "rhs_bound", None) is not None) \
        else (cj.lhs, cj.rhs)
    for text in sides:
        if isinstance(text, str):
            # a keyword in a call (`alpha=2`) names f's parameter, not
            # a parameter of the claim
            text = re.sub(r"\b[A-Za-z_]\w*\s*=(?!=)", " ", blank_strings(text))
            for name in _IDENTIFIER.findall(text):
                if name not in excluded and name not in seen:
                    seen.append(name)
    for name in cj.domain:
        # a path binding (`o.lines[*].qty`) names a parameter's field,
        # not a parameter, and keeps its own spelling
        if name.isidentifier() and name not in cj.free_vars and name not in excluded \
                and name not in seen:
            seen.append(name)
    return seen


def _is_safe_rename_symbol(symbol: str) -> bool:
    """Intent: is `symbol` safe to substitute directly into law text
    *before* `render_law_expr`'s own `ast.parse`, rather than needing
    the post-render backtick-wrap path?

    `.isidentifier()` alone isn't the real safety condition, CPython
    normalizes every identifier to NFKC at parse time (PEP 3131), so a
    string can satisfy `.isidentifier()` today and still come back a
    *different* string once `ast.parse` has touched it (`"Mₛ"`, a
    letter-category subscript, parses to a `Name` node whose id is
    `"Ms"`). A symbol that isn't NFKC-stable would render one spelling
    in the law text (already flattened by the `ast.parse`/re-emit round
    trip) and a different spelling in the `let`/domain clause (built as
    plain f-string text, never touching `ast.parse`), the same
    symbol, two spellings in one rendered line, reparsing into a
    genuinely different claim with no error raised anywhere. Requiring
    NFKC-stability in addition to `.isidentifier()` catches this before
    it happens, at the one place both the param and function paths
    already gate on `.isidentifier()`."""
    return symbol.isidentifier() and unicodedata.normalize("NFKC", symbol) == symbol


def _symbology_answers(provider, params, funcs) -> tuple[dict, dict]:
    """Intent:
        What a `symbology` provider proposes for each real parameter
        and each bound function name: `({param: symbol}, {func:
        symbol})`, with a declined name (`None`, or a hook the provider
        does not define) left out.

    Notes:
        Anything the provider raises propagates, so the caller can skip
        the provider as a whole.
    """
    symbol_for_param = getattr(provider, "symbol_for_param", None)
    symbol_for_func = getattr(provider, "symbol_for_func", None)
    param_symbols = {} if symbol_for_param is None else {
        name: symbol_for_param(name) for name in params}
    func_symbols = {} if symbol_for_func is None else {
        name: symbol_for_func(name) for name in funcs}
    return ({n: s for n, s in param_symbols.items() if s is not None},
            {n: s for n, s in func_symbols.items() if s is not None})



def _symbology_clash(param_symbols: dict, real_params) -> str | None:
    """Intent:
        Why a provider's parameter symbols cannot be used together, or
        None when they can: a symbol that spells a different real
        parameter of the claim, or one symbol proposed for two
        parameters. Either makes two parameters share a spelling in
        the rendered text.
    """
    params = set(real_params)
    owner: dict = {}
    for name, symbol in param_symbols.items():
        if symbol == name:
            continue
        if symbol in params:
            return (f"it renders parameter {name} as {symbol!r}, which is "
                    f"already the name of parameter {symbol}")
        if symbol in owner:
            return (f"it renders both {owner[symbol]} and {name} as "
                    f"{symbol!r}")
        owner[symbol] = name
    return None


def _auto_renames(cj, funcs: frozenset, unicode: bool,
                  long_param_threshold: int, canonical: bool = False):
    """`(param_renames, func_renames, suppress_glyphs)`, the first two
    are kept separate because a real parameter's rename is stated by an
    explicit `let <symbol> = <name>` clause (it's the function's actual
    argument name, needed to reparse back to the same domain key),
    while a function name has no such clause: a function name is part
    of the claim's canonical text, so only a symbology provider renames
    one, at its own binding site.

    Both sources feeding `param_renames`, a real parameter whose name
    spells a Greek letter's English word (`greek_symbol_for_name`,
    exact match), and one longer than `long_param_threshold` handed to
    the positional pool, are unicode output only: ASCII has no
    single-letter convention for an ordinary *variable* the way `f`/
    `g`/`h` (+, in unicode, `φ`/`ψ`/`χ`) already is for a *function*, so
    an arbitrary positional letter would read as noise, not a
    convention, in ASCII text, and even in unicode, a routine English
    word is common enough below ~8 characters that a lower bar would
    catch ordinary, well-chosen names too often to be welcome.

    Both draw from one shared `taken` set seeded with every name
    already this short in the claim (an existing single-letter real
    parameter or func alias, `f` itself), so neither mechanism ever
    reassigns a symbol something else in the same claim already uses.

    `suppress_glyphs` handles a real parameter named exactly `pi`, `oo`,
    `inf` or `infinity` (`_math_vocab._MATH_ATTRS`' keys; the printer
    then writes the parameter's own name), and any bound name `e` (a
    parameter, a `let` name, a function or a rename target), for which
    `_print_Exp1` writes Euler's number as `exp(1)` instead of `e`, so
    the constant and the name read back apart. Renaming was tried here first and
    rejected: `grammar._node_to_sympy` has no concept of any one
    function's real parameter names, so it always resolves a bare
    `pi`/`oo` to the math constant regardless, by the time a claim
    reaches this printer, a genuine `pi`-named parameter and the
    constant are already the identical sympy object, indistinguishable
    at render time, so renaming can only rename *every* occurrence
    (parameter and constant alike) or none; there's no way to build a
    fresh, safe replacement *symbol* either (the obvious pick, capital
    Π, silently corrupts on reparse, normalize()'s own Σ/Π -> Sum/Prod
    substitution rewrites it before any `let`-alias parsing ever runs).
    Simplest correct fix: when `pi`/`oo` is also a real parameter, just
    suppress the glyph for that render entirely and print the plain
    word instead, exactly like ASCII already does, no `let`, no
    rename, nothing to reparse differently. The real proof machinery
    was never affected either way, symbolic/_prove.py's own
    law-to-sympy walker checks a function's real `param_names` before
    falling back to `_MATH_ATTRS`, so a genuine `pi`-named parameter is
    already proven/disproven correctly regardless of how this renders."""
    from .grammar import auto_short_names, greek_symbol_for_name, reserved_names
    from ._providers import (get_provider, report_provider_failure,
                             report_provider_rejection)

    # `eps`/`epsilon`/`ε` are the claim's tolerance, not parameters to
    # rename
    from .linalg import VOCABULARY
    excluded = (funcs | {"f", "eps", "epsilon", "ε"} | set(cj.free_vars)
                | reserved_names() | VOCABULARY)
    real_params = _ordered_real_param_names(cj, excluded)

    param_renames: dict = {}
    taken = set(excluded) | {n for n in real_params if len(n) == 1}
    long_params: list = []
    # domain-declared names only, not the general real_params text scan,
    # "pi" appearing bare in a formula (an integral bound, a
    # comparison target) is just the constant, not a parameter; nobody
    # writes "for pi in [0, 100]" meaning the fixed constant, so an
    # explicit domain declaration is the actual, reliable signal that
    # "pi" was meant as a genuine varying quantity here.
    declared = {n for n in cj.domain if n not in cj.free_vars}
    # in both modes: a parameter named for infinity prints under its
    # own name, where the constant would print `inf` in ascii
    suppress_glyphs = frozenset({"pi", "oo", "inf", "infinity"} & declared)

    # A "symbology" capability, if one is registered, gets first pick of a symbol
    # for every real parameter and function name, ahead of the Greek-
    # word match and the positional pool below, in both output modes
    # (the provider, not mathema, decides which of its symbols are
    # ASCII-safe). A candidate is only accepted if it isn't already
    # `taken`, so a provider can never make two names in the same claim
    # collide with each other or with an existing single-letter name.
    #
    # Every answer is collected before any is used. A provider that
    # raises from either hook is skipped for the whole render (none of
    # its answers are used, one warning names it), so the claim renders
    # exactly as it would with no provider installed.
    provider_params: dict = {}
    provider_funcs: dict = {}
    provider = None if canonical else get_provider("symbology")
    if provider is not None:
        try:
            provider_params, provider_funcs = _symbology_answers(
                provider, real_params, cj.funcs)
        except Exception as exc:
            report_provider_failure("symbology", exc)
            provider_params, provider_funcs = {}, {}
        clash = _symbology_clash(provider_params, real_params)
        if clash is not None:
            # a parameter shown under another parameter's name reparses
            # as a different claim, so none of this provider's answers
            # are used for this render
            report_provider_rejection("symbology", clash)
            provider_params, provider_funcs = {}, {}
    for name in real_params:
        symbol = provider_params.get(name)
        if symbol is not None and symbol not in taken:
            param_renames[name] = symbol
            taken.add(symbol)

    if unicode:
        for name in real_params:
            if name in param_renames:
                continue
            symbol = greek_symbol_for_name(name)
            if symbol is not None and symbol not in taken:
                param_renames[name] = symbol
                taken.add(symbol)
        long_params = [n for n in real_params if n not in param_renames
                      and len(n) > long_param_threshold]

    func_renames: dict = {}
    for name in cj.funcs:
        symbol = provider_funcs.get(name)
        # a function symbol is never backtick-wrapped (it sits in a
        # call's own name position, where backticks aren't valid syntax
        # even post-render), so an unsafe candidate, including one
        # that's `.isidentifier()`-safe but not NFKC-stable, see
        # `_is_safe_rename_symbol`, is dropped rather than accepted, the
        # same guarantee auto_short_names' own pools already provide.
        if symbol is not None and _is_safe_rename_symbol(symbol) and symbol not in taken:
            func_renames[name] = symbol
            taken.add(symbol)

    # a function name, alias or not, is part of the canonical text, and a
    # display that shortened it would reparse to a different claim, so
    # the positional pool shortens real parameters only
    pool_renames = auto_short_names(long_params, [], unicode=unicode, taken=taken)
    param_renames.update({n: pool_renames[n] for n in long_params})
    # a name `e` the claim binds (a parameter, a `let` name, a function,
    # or a display rename) prints as that name, so Euler's number prints
    # as `exp(1)` beside it
    bound = (declared | set(cj.free_vars) | set(cj.funcs)
             | set(param_renames.values()) | set(func_renames.values()))
    if "e" in bound:
        suppress_glyphs = suppress_glyphs | {"e"}
    return param_renames, func_renames, suppress_glyphs


def canonical_claim_text(cj) -> str:
    """The one stored spelling of a claim: the ascii rendering with no
    display renaming (real parameter and function names, no symbology
    provider consulted), so the same claim produces the same bytes on
    every machine, whoever writes it and whatever display preferences
    or extensions they run. Any accepted grammar spelling (ascii,
    unicode, symbology-renamed) parses to the same Conjecture; this is
    the spelling mathema's own artifacts write back, and the basis
    `claims_fingerprint` hashes. Unicode output stays a display
    rendering, recomputed from the parse at read time, never stored.

    The text is read back before it is returned: it must parse, and
    state the same relation, the same bound names and the same string
    literal values (in expressions and in domain sets) as the claim.
    Text that fails raises `CanonicalTextError`, an `InvalidConjecture`
    naming the claim and the text."""
    from ._scan import uses_legacy_rendering
    text = render_claim_text(cj, unicode=False, canonical=True)
    if uses_legacy_rendering() or getattr(cj, "relation", None) == "policy" \
            or getattr(cj, "grammar", "mathema") != "mathema":
        return text
    problem = _reads_back_problem(cj, text)
    if problem is not None:
        from .conjecture import CanonicalTextError
        # :draft
        raise CanonicalTextError(
            f"the stored text of claim {getattr(cj, 'name', None)!r} does "
            f"not read back as the claim ({problem}): {text}",
            claim_name=getattr(cj, "name", None), problem=problem, text=text)
    return text


def _literal_values(text: str) -> list:
    """Intent:
        The value of each string literal in one expression text, as
        Python reads the expression: implicitly concatenated literals
        (`'a' 'b'`) are one value, and triple quotes and prefixes (`r`,
        `u`, `b`) are read as Python reads them. A text Python does not
        read as an expression (an `assuming` conjunct in words, say) is
        read one quoted token at a time (`_scan.mask_strings`), each
        token decoded as a literal on its own.
    """
    import ast

    from ._scan import mask_strings
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        tree = None
    if tree is not None:
        return [repr(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, (str, bytes))]
    values = []
    for literal in mask_strings(text)[1]:
        try:
            values.append(repr(ast.literal_eval(literal)))
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            values.append(literal)
    return values


def _string_values(cj) -> list:
    """Intent:
        Every string literal value a conjecture states, sorted: those in
        its expressions (sides, chain links, and each conjunct of its
        premise, as `_literal_values` reads them) and the string members
        of its domain sets (read as written), each tagged with where it
        sits.
    """
    from .conjecture import _split_top_and
    texts = [cj.lhs, cj.rhs]
    texts += [t for link in (getattr(cj, "links", None) or []) for t in (link[0], link[2])]
    if isinstance(cj.assuming, str) and cj.assuming:
        premise = re.sub(r"^assuming\s+", "", cj.assuming.strip())
        try:
            texts += _split_top_and(premise)
        except Exception:
            texts.append(premise)
    values = [("expression", v) for t in texts if isinstance(t, str) and t
              for v in _literal_values(t)]
    from .domain import _as_domain
    for name, bound in (cj.domain or {}).items():
        try:
            pieces = _as_domain(bound).pieces
        except Exception:
            pieces = ()
        for piece in pieces:
            if isinstance(piece, frozenset):
                values.extend(("domain", name, v) for v in piece if isinstance(v, str))
    return sorted(values)


def _read_back_shape(cj) -> tuple:
    """Intent:
        What a reading of a claim's stored text has to keep: its
        relation, its negation, its bound domain names, and its string
        literal values.
    """
    return (cj.relation, bool(getattr(cj, "negated", False)),
            tuple(sorted(cj.domain or {})), tuple(_string_values(cj)))


def _reread(text: str, context: tuple) -> tuple:
    """Intent:
        `text` read back as a claim: `(None, its read-back shape)`, or
        `(the reason, None)` when it does not parse. `context` is the
        render context the reading happens under. Inside a run scope
        (`_run_scope.run_scope`) a text read once under one context is
        not read again in that run; outside one, every call reads it.
    """
    from .conjecture import InvalidConjecture
    from .conjecture import claim as _claim
    kept = _run_scope.kept("claim_read_back")
    if kept is not None and (text, context) in kept:
        return kept[(text, context)]
    try:
        back = _claim(text)
    except InvalidConjecture as e:
        # :draft
        found: tuple = (f"it does not parse ({e})", None)
    else:
        found = (None, _read_back_shape(back))
    if kept is not None:
        kept[(text, context)] = found
    return found


def _reads_back_problem(cj, text: str) -> "str | None":
    """Intent:
        Why `text`, rendered as `cj`'s canonical text, does not read
        back as `cj`, or None when it does: it parses and keeps the
        relation, the bound names and the string literal values.
    """
    from .grammar import (_BAR_MATRICES, _COMPLEX_NAMES, _ORDERED_MATRICES,
                          _RENDER_MATRICES)
    context = (_BAR_MATRICES.get(), _COMPLEX_NAMES.get(),
               _ORDERED_MATRICES.get(), _RENDER_MATRICES.get())
    problem, shape = _reread(text, context)
    if problem is not None:
        return problem
    want = _read_back_shape(cj)
    for i, what in enumerate(("relation", "negation", "bound names",
                              "string literal values")):
        if shape[i] != want[i]:
            # :draft
            return f"it reads back with other {what}"
    return None


def _strip_pinned_regions(assuming: str) -> str:
    """Intent:
        The assuming clause with every `--> <region>` pin removed, per
        conjunct: `assuming f is defined --> b != 0 and lemma --> x > 0`
        becomes `assuming f is defined and lemma`. A conjunct with no
        arrow (a plain relation premise) passes through whole. An arrow
        or an ` and ` inside a string literal (as `_scan.mask_strings`
        reads them) is part of the literal and never cuts or splits.

    Notes:
        The pinned region is resolved evidence, recomputed at
        verification, not part of what the author asserted, so it must
        not participate in claim identity: a record whose pin moved
        because the code moved is stale, not re-authored.
    """
    import re as _re

    from ._scan import mask_strings, unmask_strings
    from .conjecture import _split_top_and
    text = _re.sub(r"^assuming\s+", "", assuming.strip())
    masked, literals = mask_strings(text)
    kept = [_before_region_arrow(part) for part in _split_top_and(masked)]
    return "assuming " + unmask_strings(" and ".join(k for k in kept if k), literals)


def _before_region_arrow(part: str) -> str:
    """Intent:
        The text of one `assuming` conjunct before the first arrow
        (`-->`, `=>` or `⟹`) that begins an advisory region, with
        leading and trailing whitespace removed. A conjunct with no
        arrow comes back stripped and otherwise unchanged.
    """
    cut = len(part)
    for arrow in ("-->", "=>", "⟹"):
        at = part.find(arrow)
        if at != -1 and at < cut:
            cut = at
    return part[:cut].strip()


def fingerprint_text(cj) -> str:
    """Intent:
        The identity spelling of a claim: `canonical_claim_text` with
        every advisory `-->` region stripped from the assuming clause.
        Two claims are the same claim exactly when this string is
        equal; a claim is re-authored exactly when it changes.
    """
    from dataclasses import replace
    if cj.assuming and ("-->" in cj.assuming or "=>" in cj.assuming
                        or "⟹" in cj.assuming):
        cj = replace(cj, assuming=_strip_pinned_regions(cj.assuming))
    return canonical_claim_text(cj)


def render_claim_text(cj, *, unicode: bool | None = None,
                      long_param_threshold: int = 8,
                      canonical: bool = False,
                      show_missing: bool = True) -> str:
    """The alternative to declare()'s structured-dict shape: one
    parseable string a person can copy straight back into `claim(...)`
    and get an equivalent Conjecture, domain/funcs/free_vars
    reassembled as leading `let`/`for` clauses rather than left in
    separate fields, which is what declare()'s own `statement`/`domain`/
    `funcs` split can never do alone (that split is why a claim never
    round-tripped through a verified record as one string before this
    function existed).

    `unicode` picks between two output spellings of the *same* claim
    (`≤`/`∈`/`⊂` vs `<=`/`in`/`subset`, see grammar.render_law_expr),
    neither is a fallback, both must parse back to an equivalent claim.
    Left unstated (`None`, the default), it follows the global
    `grammar.get_unicode_output()` preference; pass it explicitly to pin
    one spelling regardless of that global setting.

    Known, accepted lossiness: an *aliased* `let name = other_param`
    binding (forcing two real parameters equal) leaves no trace in
    `cj.lhs` once parsed; `m` is already fully substituted into
    `f((m1),x1,(m1),x2)` by the time a Conjecture exists. Re-rendering
    reproduces the resolved *effect* (`m1` written twice, no `let`
    needed at all), never the original alias spelling, a different
    string, the same claim. A `funcs` entry whose value is a live
    callable is spelled `let g = <module.qualname>` when `callable_ref`
    finds an importable path resolving back to it, the same reference
    declare() stores; a callable with no such path (a lambda, a nested
    function) has no text spelling and is left out, not an error, since
    the resulting claim is still valid text, just missing that one
    bound-function definition, exactly as incomplete as declare()'s own
    dict would be for the same claim.

    Auto-lets a real parameter's name to a short spelling, with its own
    synthesized `let` clause stating the substitution explicitly rather
    than leaving a reader to guess why a name changed spelling, unicode
    output only:

    - A real parameter whose name spells a Greek
      letter's English name (`theta`, `alpha`, ...) auto-lets to the
      actual symbol (`θ`, `α`, ...), the same bridge a claim's own
      text already builds by hand (`let \\alpha = alpha`, see
      grammar.py's Greek-letter tests), done automatically wherever the
      name alone already says which symbol was meant. A real parameter
      longer than `long_param_threshold` characters (default 8) not
      already covered by that exact match also auto-lets, to a short,
      literature-style spelling (`grammar.auto_short_names`), `x`
      first, then a fixed pool mixing Latin and a curated set of Greek
      letters, purely positional. Both are unicode-only: ASCII has no
      single-letter convention for an ordinary *variable* the way
      `f`/`g`/`h` already is for a *function*, so a positional
      letter would read as noise there, not a convention, ASCII
      output always keeps a real parameter's plain, authored word.
    - A function name, a `let` alias included, is never shortened:
      it is part of the claim's canonical text, and a display that
      renamed it would reparse to a different claim.

    Separately (no `let`, no rename): a real parameter named exactly
    `pi` or `oo` suppresses that constant's usual unicode glyph
    (`π`/`∞`) for this render, printing the plain word instead; see
    `_auto_renames`'s own docstring for why suppressing beats renaming
    here.

    Bars around a matrix read as its determinant, so the `abs` of a
    matrix the claim's domain declares keeps its call spelling."""
    if getattr(cj, "relation", None) == "domains":
        from . import domain_relations
        from .grammar import get_unicode_output
        glyphs = get_unicode_output() if unicode is None else unicode
        stated = domain_relations.parse(f"{cj.lhs} {cj.rhs}")
        return stated.text(unicode=bool(glyphs) and not canonical)
    if getattr(cj, "relation", None) == "policy":
        from .policy import parse_policy, policy_text
        body = f"{cj.lhs} {cj.rhs}".strip()
        stated = parse_policy((f"{cj.assuming}, " if cj.assuming else "") + body)
        return policy_text(stated) if stated is not None else body
    from .grammar import _BAR_MATRICES, bars_over_matrices, complex_in_view
    from .linalg import declared_matrix_names
    mats = declared_matrix_names(cj.domain) | _BAR_MATRICES.get()
    over_c = {p for p, b in (cj.domain or {}).items()
              if b == "C" or getattr(b, "base_type", None) == "C"}
    with bars_over_matrices(mats), complex_in_view(over_c):
        return _render_claim_text(cj, unicode=unicode,
                                  long_param_threshold=long_param_threshold,
                                  canonical=canonical,
                                  show_missing=show_missing)


def _render_binding(name: str, bound, unicode: bool, show_missing: bool) -> str:
    """Intent:
        One `for` binding's domain as the claim text states it: a path
        into a language's member (`o.lines[*].qty`) spells the hole
        class as the word in both modes and admits neither kind unless
        it says so.
    """
    from .domain import PATH_DEFAULTS, render_domain
    path = not name.isidentifier()
    return render_domain(bound, ascii_mode=not unicode, show_missing=show_missing,
                         words=path, defaults=PATH_DEFAULTS if path else None)


def _infinity_spelled(text: str, unicode: bool) -> str:
    """A domain's text with an infinite bound spelled `∞` in unicode, so a
    line spells infinity one way in its domain and its law."""
    import re as _re
    return _re.sub(r"\binf\b", "∞", text) if unicode else text


def _domain_text(bound, unicode: bool, show_missing: bool) -> str:
    """Intent:
        One binding's domain as the claim displays it: the domain
        renderer's text, with an infinite bound spelled `∞` in unicode
        so a line spells infinity one way in its domain and its law.
    """
    import re as _re

    from .grammar import render_domain
    text = render_domain(bound, ascii_mode=not unicode, show_missing=show_missing)
    return _re.sub(r"\binf\b", "∞", text) if unicode else text


def _render_claim_text(cj, *, unicode: bool | None,
                       long_param_threshold: int,
                       canonical: bool, show_missing: bool = True) -> str:
    """Intent:
        `render_claim_text`'s rendering, under whatever bar reading
        `grammar.bars_over_matrices` has set.
    """
    from .grammar import (display_len, display_norm_bars, get_unicode_output,
                          norm_bars_written, render_law_expr)
    from ._providers import get_provider, report_provider_failure
    from ._scan import sub_outside_strings

    if unicode is None:
        unicode = get_unicode_output()
    funcs = frozenset(cj.funcs)
    param_renames, func_renames, suppress_glyphs = _auto_renames(
        cj, funcs, unicode, long_param_threshold,
        canonical=canonical)

    # Same symbology capability as _auto_renames; here it may also say
    # whether an unbounded domain's missing side prints explicitly
    # (default True, matching render_domain's own default). `None` from
    # show_missing means "no opinion", so it defers to the True default
    # rather than being treated as a False override, and a provider that
    # raises is reported once and treated the same way: a provider never
    # crashes a render.
    provider = None if canonical else get_provider("symbology")
    sep = ", "
    domain_show_missing = show_missing
    if provider is not None:
        provider_says = getattr(provider, "show_missing", None)
        if provider_says is not None:
            try:
                result = provider_says(cj)
            except Exception as exc:
                report_provider_failure("symbology", exc)
                result = None
            if result is not None:
                domain_show_missing = result
    # render_law_expr's own `funcs` set gates which call-shaped names it
    # accepts as a bound function rather than rejecting them as
    # unrenderable syntax; it has to see the *renamed* spelling too,
    # since apply_renames has already rewritten any call site in the
    # text by the time this reaches it.
    renamed_funcs = frozenset(func_renames.get(name, name) for name in funcs)

    # A future symbology capability can supply an arbitrary symbol string for a real
    # parameter, not every string is safe to substitute in as-is (a
    # true Unicode digit-subscript like "σ₁" fails .isidentifier()
    # outright; "σ1"/"σₓ" pass it, since letter-category subscripts are
    # identifier-safe while digit/symbol-category ones aren't, but
    # .isidentifier() alone isn't the full safety condition either, see
    # `_is_safe_rename_symbol`). An unsafe symbol can never be
    # substituted into text *before* render_law_expr; that function's
    # own round trip is `ast.parse` then re-emit, and either backticks
    # aren't valid Python syntax at all (a non-identifier symbol fails
    # to parse immediately), or, more subtly, an identifier-safe-but-
    # NFKC-unstable symbol parses fine but silently comes back a
    # *different* string once ast.parse's own PEP 3131 normalization
    # has touched it. Either way, the substitution has to happen
    # *after* render_law_expr has already produced valid, canonical
    # text, as a plain string replace on its output, the real
    # parameter name is left untouched going *into* render_law_expr (a
    # normal, safe identifier, so parsing succeeds normally and nothing
    # about it can be flattened) and only swapped for the backtick-
    # wrapped symbol once safely out the other side. Wrapping it in
    # backticks at all round-trips correctly through grammar.py's own
    # backtick-alias mechanism, which resolves it away unchanged before
    # `for`/body parsing ever runs on a *reparse*, so this never needs
    # parse_binding or ast.parse to understand backtick syntax directly,
    # only extract_let_bindings's existing one does. A function symbol
    # is never wrapped this way; it sits in a call's own name position
    # (`g(x)`), where backticks aren't valid syntax at all even post-
    # render, so auto_short_names' own pools must always, and already
    # do, produce a function symbol that's safe by this same test.
    safe_param_renames = {n: s for n, s in param_renames.items() if _is_safe_rename_symbol(s)}
    unsafe_param_renames = {n: s for n, s in param_renames.items() if not _is_safe_rename_symbol(s)}

    # a name followed by a single `=` is a keyword in a call (`f(x,
    # alpha=2)`), the function's own parameter name, never renamed
    not_keyword = r"(?!\s*=(?!=))"

    def apply_safe_renames(text: str) -> str:
        for name, symbol in func_renames.items():
            text = sub_outside_strings(rf"\b{re.escape(name)}\b", symbol, text)
        for name, symbol in safe_param_renames.items():
            text = sub_outside_strings(rf"\b{re.escape(name)}\b{not_keyword}", symbol, text)
        return text

    def apply_unsafe_backticks(text: str) -> str:
        for name, symbol in unsafe_param_renames.items():
            text = sub_outside_strings(rf"\b{re.escape(name)}\b{not_keyword}",
                                       f"`{symbol}`", text)
        return text

    _REL_GLYPH = {"==": "=", "<=": "≤" if unicode else "<=",
                  ">=": "≥" if unicode else ">=", "!=": "≠" if unicode else "!=",
                  "~=": "≈" if unicode else "~=", "<": "<", ">": ">",
                  "=:=": "≡" if unicode else "=:=",
                  "in": "∈" if unicode else "in",
                  "not in": "∉" if unicode else "not in"}
    lhs_text, rhs_text = apply_safe_renames(cj.lhs), apply_safe_renames(cj.rhs)
    # the names that are matrices: the bars' reading, the claim's own
    # R^(m,n) names, and those a caller holding the signature supplies,
    # each under its displayed spelling
    from .grammar import _BAR_MATRICES, _RENDER_MATRICES
    from .linalg import declared_matrix_names
    mats = frozenset(
        safe_param_renames.get(m, m) for m in
        declared_matrix_names(cj.domain) | _BAR_MATRICES.get()
        | _RENDER_MATRICES.get())
    if cj.links:
        # a chained comparison: render the full chain (first link's lhs,
        # then each link's relation and rhs), which reparses compactly
        # through split_relation_chain, the whole claim, not just the
        # first link cj.lhs/cj.rhs happen to hold
        def _term(t):
            return apply_unsafe_backticks(render_law_expr(
                apply_safe_renames(t), renamed_funcs, unicode, suppress_glyphs,
                mats))
        pieces = [_term(cj.links[0][0])]
        for link_lhs, link_rel, link_rhs in cj.links:
            pieces.append(_REL_GLYPH[link_rel])
            pieces.append(_term(link_rhs))
        statement = " ".join(pieces)
    elif cj.relation == "raises":
        # no ast.parse round trip on cj.rhs (the exception name) at
        # all, and lhs here is render_law_expr's own safe output,
        # backtick substitution applies post-render either way.
        lhs = apply_unsafe_backticks(render_law_expr(lhs_text, renamed_funcs, unicode, suppress_glyphs,
                mats))
        statement = f"raises({lhs}, {cj.rhs})" if cj.rhs else f"raises({lhs})"
    elif cj.relation in examine_predicates():
        # never reaches render_law_expr/ast.parse at all, a plain
        # f-string, so the backtick substitution can apply directly.
        # Unicode mode prefers the postfix reading (`x is pole safe`,
        # spaces for underscores); ascii keeps the call form.
        # normalize() folds either spelling back on reparse.
        lhs_display = apply_unsafe_backticks(lhs_text)
        # the postfix reading (`A is symmetric`) only reparses for a
        # bare-identifier subject; an expression argument (`f(A)`,
        # `A @ B`, a matrix predicate's own reach) keeps the call form
        # in both modes so it round-trips
        if unicode and lhs_display.isidentifier():
            statement = f"{lhs_display} {cj.relation.replace('_', ' ')}"
        else:
            statement = f"{cj.relation}({lhs_display})"
    elif getattr(cj, "rhs_bound", None) is not None:
        # a membership in a domain: the rhs is domain text, rendered
        # as written, never through the expression renderer
        lhs = apply_unsafe_backticks(render_law_expr(lhs_text, renamed_funcs, unicode, suppress_glyphs,
                mats))
        statement = f"{lhs} {_REL_GLYPH[cj.relation]} {_membership_rhs(cj, unicode)}"
    else:
        lhs = apply_unsafe_backticks(render_law_expr(lhs_text, renamed_funcs, unicode, suppress_glyphs,
                mats))
        rhs = apply_unsafe_backticks(render_law_expr(rhs_text, renamed_funcs, unicode, suppress_glyphs,
                mats))
        statement = f"{lhs} {_REL_GLYPH[cj.relation]} {rhs}"
    if getattr(cj, "negated", False):
        # the negation is part of the claim, whatever shape the
        # statement took above
        statement = f"not {statement}"
    # the length of a value reads as `len(...)`; `len` is sugar for
    # `dim(..., 0)`, so the text reparses to the same canonical form
    language_len = True
    statement = display_len(statement)
    # a norm the author wrote with double bars is displayed with them,
    # the order a subscript (`||x||_2`, `‖x‖₂`); `norm(...)` written as
    # the call stays the call. The canonical text keeps the call in
    # every case, so the two spellings are one claim with one
    # fingerprint, and the bars are stored beside the claim (`declare`)
    # for the display. `display_norm_bars` is the inverse of the bar
    # fold, so the displayed text reparses to the same canonical form
    if not canonical and norm_bars_written(getattr(cj, "raw", "")):
        statement = display_norm_bars(statement, unicode)

    # let/for's own displayed symbol never reaches ast.parse individually
    # (both are plain f-string text, joined into the final claim string
    # directly), so an unsafe symbol can be backtick-wrapped right here,
    # unlike the body text above, no post-render step is needed. Must
    # use the same `_is_safe_rename_symbol` test the body text above
    # does, not bare `.isidentifier()`, otherwise an NFKC-unstable
    # symbol would render bare here (`let Mₛ = money_supply`) but
    # backtick-wrapped in the law (`` `Mₛ` ``, since the law's own
    # unsafe-symbol set already includes it), the same one-symbol-two-
    # spellings-in-one-line bug this whole fix exists to prevent, just
    # moved to a different pair of lines.
    def _display_symbol(symbol: str) -> str:
        return symbol if _is_safe_rename_symbol(symbol) else f"`{symbol}`"

    # a live callable is spelled by the importable path that resolves
    # back to it, the same reference declare() stores; one with no such
    # path has no text spelling and is left out
    scope_bound: frozenset = getattr(cj, "scope_bound", frozenset())
    func_refs = {name: (ref if isinstance(ref, str)
                        else None if name in scope_bound
                        else callable_ref(ref))
                 for name, ref in cj.funcs.items()}
    # a bound function keeps its own binding under its own name, and a
    # display symbol for it is introduced as an alias of that name
    # (`let g = numpy.exp, let E = g`), which the reparse resolves back
    # to the same function under the same name, so the claim is the same
    under_test: frozenset = getattr(cj, "under_test", frozenset())
    let_segments = [f"let {name} = {ref}"
                    for name, ref in func_refs.items()
                    if name not in under_test
                    # a parse-time placeholder (a bare call name awaiting
                    # scope resolution, value == its own name) and a
                    # scope-bound name have no binding to state
                    if ref is not None and ref != name]
    let_segments += [f"let {symbol} = {name}"
                     for name, symbol in func_renames.items()]
    let_segments += [f"let {_display_symbol(symbol)} = {name}"
                     for name, symbol in sorted(param_renames.items())]
    let_segments += [
        f"let {name} be "
        f"{_infinity_spelled(_render_constant(cj.domain[name], unicode, domain_show_missing), unicode)}"
        for name in sorted(cj.free_vars) if name in cj.domain]
    let_segments += [f"let {name} be {value!r}" for name, value in
                     sorted((getattr(cj, "param_pins", None) or {}).items())]
    if pseudo_infinity_bounds_something(cj):
        # the operational infinity magnitude, in the one claim-text
        # spelling (the bars mean magnitude, applied symmetrically),
        # stated only where it can bound an unbounded direction (P8)
        _, pinf_hi = pseudo_infinity_range(cj.pseudo_infinity)
        let_segments.append(
            f"let |{'∞' if unicode else 'inf'}| be "
            f"{exact_float_text(pinf_hi, f'{pinf_hi:g}')}")
    membership = "∈" if unicode else "in"
    for_segments = [
        f"{_display_symbol(param_renames[name]) if name in param_renames else name} "
        f"{membership} "
        f"{_infinity_spelled(_render_binding(name, bound, unicode, domain_show_missing), unicode)}"
        for name, bound in cj.domain.items() if name not in cj.free_vars]

    parts = []
    if cj.assuming:
        # the precondition is part of the claim; rendered output must
        # carry it (terse input, explicit output), leading the claim
        # the same way the canonical input spelling does. Unicode mode
        # displays the is_* predicate vocabulary spaced, matching the
        # predicate statements themselves.
        # already canonical (grammar._canonical_assuming spells the
        # definedness premise `f is defined`), so nothing to rewrite
        assuming_text = display_len(cj.assuming) if language_len else cj.assuming
        # the premise is canonical text (`norm(x) > 0`, `abs(x) > 0`); it
        # is displayed the way the statement is, with the author's norm
        # bars and a single-term absolute value as bars
        if not canonical:
            from .grammar import _abs_calls_to_bars
            if norm_bars_written(getattr(cj, "raw", "")):
                assuming_text = display_norm_bars(assuming_text, unicode)
            assuming_text = _abs_calls_to_bars(assuming_text)
        if unicode:
            for joined in sorted(examine_predicates()):
                assuming_text = assuming_text.replace(
                    joined, joined.replace("_", " "))
        parts.append(assuming_text)
    if let_segments:
        parts.append(sep.join(let_segments))
        if not for_segments:
            # `name = expr` straight after a let run reads as one more
            # binding, so an equation with a bare-name side is spelled
            # with `==` there
            statement = re.sub(r"^(\s*\w+\s*)=(?![=:])", r"\1==",
                               statement, count=1)
    if for_segments:
        parts.append(("∀ " if unicode else "for ") + sep.join(for_segments))
    if getattr(cj, "outcome", ""):
        # the outcome clause trails the statement, in the canonical
        # ascii marker; extract_outcome_clause reads any accepted
        # spelling back off raw text before every other section
        statement = f"{statement} {'⟹' if unicode else '=>'} {cj.outcome}"
    if not parts:
        return statement
    return sep.join(parts) + sep + statement


def _single_value(dom) -> "float | None":
    """Intent:
        The one value a domain holds when it is a single closed point
        (`[1.0, 1.0]`, or the point `let axis be 1` reads as), with no
        value excluded and no dimensions; None otherwise.
    """
    from .domain import is_sentinel
    if len(dom.pieces) != 1 or dom.dims \
            or any(not is_sentinel(v) for v in dom.excluded):
        return None
    piece = dom.pieces[0]
    if not isinstance(piece, tuple) or isinstance(piece, frozenset) or len(piece) != 2:
        return None
    if not (getattr(piece, "closed_lo", True) and getattr(piece, "closed_hi", True)):
        return None
    lo, hi = piece
    if isinstance(lo, bool) or not isinstance(lo, (int, float)) or lo != hi:
        return None
    return float(lo)


def _render_constant(bound, unicode: bool, show_missing: bool) -> str:
    """A claim constant's bound (`let c be [-5.0, 5.0]`): its interval
    alone when it admits nothing missing, as a constant's bound does
    unless the claim writes otherwise, else the whole domain, completed
    as a constant's (no hole and no absence beyond what it writes). A
    real constant that holds one value is that value (`let axis be 1`)."""
    import math

    from .domain import MissingDefaults, _as_domain, admitted, complete, render_domain
    from dataclasses import replace
    dom = _as_domain(bound)
    if dom.policy is None:
        dom = complete(dom, MissingDefaults(False, (), "constant", annotated=False))
    # a constant is no parameter, so nothing is judged at a missing
    # value written beside it: its bound states the whole of what it
    # admits in a type clause
    dom = replace(dom, named=())
    absent, holes = admitted(dom)
    if not absent and not holes and not dom.explicit_type and dom.base_type == "R":
        point = _single_value(dom)
        if point is not None and math.isfinite(point):
            return exact_float_text(point, f"{point:g}")
        return render_domain(dom, ascii_mode=not unicode, show_missing=False,
                             always_show_type=False)
    return render_domain(dom, ascii_mode=not unicode, show_missing=show_missing)


def _membership_rhs(cj, unicode: bool) -> str:
    """A membership's right-hand side as written, except a set of missing
    words (`{missing}`, `{None}`), which renders in the words of the
    mode: `{∅}` in unicode, `{absent}` for absence."""
    from .domain import _as_domain, is_sentinel, render_domain
    bound = cj.rhs_bound
    members = bound if isinstance(bound, frozenset) else None
    if members is None:
        try:
            dom = _as_domain(bound)
        except Exception:
            return cj.rhs
        if len(dom.pieces) != 1 or not isinstance(dom.pieces[0], frozenset):
            return cj.rhs
        members = dom.pieces[0]
    if not members or not all(is_sentinel(v) for v in members):
        return cj.rhs
    return render_domain(bound, ascii_mode=not unicode)
