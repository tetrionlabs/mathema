# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The mathema command line.

    mathema check pkg.mod:fn [--claim "f(-x) == -f(x)"]   # one function or
                                                          #  one claim, interactively
    mathema verify [--root .]                  # test runner: every recorded
                                               #  function whose form changed
    mathema verify --status                    # fresh/stale sweep over
                                               #  @track_claims-tagged functions
    mathema audit mypkg [mypkg.sub ...]        # population report: claimed?
                                               #  derivable? test-covered?
    mathema init mypkg [mypkg.sub ...]         # scaffold bare claim stubs
                                               #  for everything unclaimed

`check` is the interactive face: adjudicate one file, one function, or one
ad-hoc claim, the way you would from a notebook. Lenient by default.

`verify` is the test-runner face and the CI gate: it sweeps the spec
store, re-adjudicates every function whose `form` hash no longer matches
its record (new or changed code), and refreshes the machine records so the
next run has a baseline. A falsified claim fails the run in every mode,
and so does an unknown claim until a human accepts the risk
(`mathema accept --as risk`), an unadjudicated claim in an agentic
loop is indistinguishable from one that would have failed. Accepted
risk passes in every mode, named in the row. Strict by default: an
unverifiable (skipped) claim nobody accepted, or a
silently-unenforced declared domain also fails; `--lenient` relaxes
those structural cases to informational-only, never the wrong or
undecided ones. An unresolved global name fails in every mode.

Every command resolves its target through `mathema.targets.resolve`,
so one grammar covers dotted names, `module:function` forms, and file
paths (imported with real package context) everywhere. Exit codes:
0 clean; 1 gate failure; 2 usage, target, or authoring error; 130
interrupted.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import NoReturn

from .targets import TargetError, resolve, resolve_function
from ._signatures import callable_signature


def _require_readable_policy(verb: str, root: str) -> None:
    """Intent:
        Stop `verb` with exit 2 when `.mathema/meta/policy.yaml` under
        `root` sets a value the gate cannot read: a `transitions:`
        entry outside the kinds, modes and actions, or an
        `accepted_risk_lifetime_days` that is not a positive whole
        number. The line names the entry and its value."""
    from .auth import accepted_risk_lifetime, load_policy
    from .transitions import load_actions
    try:
        load_actions(root)
        accepted_risk_lifetime(load_policy(root))
    except ValueError as e:
        _bad_argument(f"mathema {verb}: unreadable policy "
                      f".mathema/meta/policy.yaml: {e}")


def _bad_argument(message: str) -> NoReturn:
    """Intent:
        Stop the command on a bad argument: `message` goes to stderr as
        one line and the process exits 2, the could-not-run code of the
        exit-code contract (distinct from 1, a gate that ran and
        failed)."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


class _Parser(argparse.ArgumentParser):
    """The argument parser with the exit-code contract's error shape: a
    usage error is one line on stderr and exit 2, pointing at `--help`
    rather than printing the usage block."""

    def error(self, message: str) -> NoReturn:
        _bad_argument(f"{self.prog}: {message} (see `{self.prog} --help`)")


def _non_negative_int(text: str) -> int:
    """An argparse type: an integer that is zero or more."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a whole number, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {value}")
    return value


def _parse_domain(items: list[str]) -> dict:
    import math

    from .grammar import Interval

    out = {}
    for item in items or []:
        try:
            name, rng = item.split("=", 1)
            lo_text, hi_text = rng.split(":", 1)
            lo, hi = float(lo_text), float(hi_text)
        except ValueError:
            _bad_argument(f"mathema: bad --domain {item!r}; expected name=lo:hi")
        if not name.strip():
            _bad_argument(f"mathema: bad --domain {item!r}; the parameter "
                          f"name is empty")
        if math.isnan(lo) or math.isnan(hi):
            _bad_argument(f"mathema: bad --domain {item!r}; a NaN endpoint "
                          f"bounds nothing")
        if lo > hi:
            _bad_argument(f"mathema: bad --domain {item!r}; the interval is "
                          f"inverted (lo > hi)")
        out[name.strip()] = Interval(lo, hi)
    return out


def _validate_trials_scale(scale: float) -> None:
    # a factor above 1 is clamped to 1 downstream; NaN compares false
    # both ways, so it is refused here along with zero and below
    if not scale > 0:
        _bad_argument(f"mathema: --trials-downscale must be > 0, got {scale!r}")


class _DeprecatedTrialsScale(argparse.Action):
    """`--trials-scale`, the old spelling of `--trials-downscale`: the
    same value, with a deprecation note on stderr."""

    def __call__(self, parser, namespace, values, option_string=None):
        print("mathema: --trials-scale is deprecated and will be removed in "
              "0.7; use --trials-downscale", file=sys.stderr)
        setattr(namespace, self.dest, values)


def _add_trials_downscale(sub) -> None:
    sub.add_argument("--trials-downscale", dest="trials_scale", type=float,
                     default=1.0, metavar="FACTOR",
                     help="shrink the probe-route trial budget by this factor "
                          "(FACTOR > 0, e.g. 0.25) for faster dev-loop "
                          "iteration; a value above 1 is clamped to 1, so it "
                          "never scales upward, and never below a floor that "
                          "still guarantees real evidence")
    sub.add_argument("--trials-scale", dest="trials_scale", type=float,
                     action=_DeprecatedTrialsScale, help=argparse.SUPPRESS)


def _check_rows(args) -> list[dict]:
    from . import check
    from .authoring import retrieve
    from .records import claim_row
    from .spec import load_declared, load_verified
    from .verify import (_accepted_risk, _lapsed_risk, gate, split_unparseable_entry,
                         unparseable_claim_message)

    _validate_trials_scale(args.trials_scale)

    rows = []
    root = getattr(args, "root", ".")
    target = resolve(args.target, root)
    if not target.functions:
        raise TargetError(f"no functions found in {args.target}")
    domain = _parse_domain(args.domain)
    if domain:
        params: set = set()
        for fn in target.functions.values():
            try:
                params |= set(callable_signature(fn).parameters)
            except (TypeError, ValueError):
                continue
        unknown = sorted(set(domain) - params)
        if unknown:
            _bad_argument(f"mathema: bad --domain: {', '.join(unknown)} is "
                          f"not a parameter of any function in "
                          f"{args.target}")
    verified_store = load_verified(root)
    declared_store = load_declared(root)
    from .compendium import external_premises, install
    install(root)
    premises = external_premises(root, verified=verified_store)
    for name, fn in sorted(target.functions.items()):
        # a declared claim that does not parse is named on its own line
        # and the function's other claims are checked, as in verify
        entry, unreadable = split_unparseable_entry(
            retrieve(fn, root, store=declared_store))
        authoring_errors = [
            unparseable_claim_message(
                name, claim_name, (declared_store.get(name) or {}).get("source"),
                error, rerun="check")
            for claim_name, error in unreadable]
        rec = check(fn, claims=list(args.claim) if args.claim else None,
                    domain=domain or None,
                    trials_downscale=args.trials_scale,
                    declared=entry,
                    known_premises=premises)
        # the one gate (verify.gate): provenance population, so a
        # falsified suggestion surfaces in the printed detail (real
        # knowledge, and a reason not to adopt) but never gates;
        # pre-adoption, it is nobody's claim. Risk a human accepted on
        # this key's verified record is honored here the same as in
        # the verify sweep.
        stored_entry = (verified_store.get(name) or {}).get("entry")
        accepted = _accepted_risk(stored_entry)
        report = gate(rec.probes, strict=args.strict,
                      accepted_risk=accepted,
                      lapsed_risk=_lapsed_risk(stored_entry),
                      unresolved=rec.facts.unresolved, key=name)
        proven, holds = report.proven, report.holds
        total = (proven + holds + report.refuted + report.skipped
                 + report.unknown + report.owned)
        verified = proven + holds + report.refuted   # refutation is knowledge
        problems = authoring_errors + report.problems
        # the runtime type to annotate, for each parameter the body
        # uses as a vector while the signature names none: always when
        # a list cannot serve that use, else when a claim was skipped
        # as misspecified over it
        hints = [h["text"] for h in (rec.facts.runtime_hints or {}).values()
                 if h.get("strong") or any(h["text"] in (p.note or "")
                                           for p in rec.probes)]
        warnings = list(dict.fromkeys(
            said for p in rec.probes
            for said in (p.meta or {}).get("mathema.let_warning") or ()))
        rows.append({"name": name, "tier": rec.facts.tier,
                     "effects": (rec.meta or {}).get("mathema.effects"),
                     "identity": {"form": rec.facts.form, "sig": rec.facts.sigh},
                     "proven": proven, "holds": holds, "refuted": report.refuted,
                     "falsified": report.falsified,
                     "invalidated": report.invalidated,
                     "transitions": report.transitions,
                     "unverifiable": report.skipped + report.owned,
                     "skipped": report.skipped,
                     "misspecified": report.misspecified,
                     "accepted_risk": report.owned,
                     "unknown": report.unknown,
                     "verified": verified, "total": total,
                     "coverage": f"{verified}/{total}" if total else "0/0",
                     "claims": rec.to_spec()["claims"],
                     "claim_rows": [claim_row(p, accepted_risk=accepted)
                                    for p in rec.probes],
                     "problems": problems,
                     "policy": list(report.unaccounted),
                     **({"authoring_errors": authoring_errors}
                        if authoring_errors else {}),
                     **({"hints": hints} if hints else {}),
                     **({"warnings": warnings} if warnings else {})})
    return rows


def _witness_json(value):
    """Intent:
        `value` with every part JSON has no spelling for (an instance of
        a dataclass or any other class) written as its repr, the text
        the plain report shows; mappings, lists and tuples recurse.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _witness_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_witness_json(v) for v in value]
    return repr(value)


def _claims_json(claims):
    """Intent:
        A row's claim records made writable as JSON (`_witness_json`):
        a witness's own values, a domain over complex numbers, any value
        a claim record holds that JSON has no spelling for, as its repr.
    """
    if not isinstance(claims, list):
        return claims
    return [_witness_json(c) for c in claims]


def _format_check(rows: list[dict], fmt: str) -> str:
    from . import SPEC_VERSION, __version__
    from .analysis import tier_word
    from .verify import summary_counts

    if fmt == "compact":
        # the adjudication agent shape: stance/source/gates per row,
        # counterexample present iff refuted, blocked_by iff blocked; a
        # value JSON has no spelling for is written as the plain report
        # shows it, its repr
        import json
        payload = [{"key": r["name"], "passed": not r["problems"],
                    "problems": r["problems"], "claims": r["claim_rows"]}
                   for r in rows]
        return json.dumps(payload, separators=(",", ":"), default=repr)
    if fmt == "json":
        import json
        totals = {"functions": len(rows),
                  "verified": sum(r["verified"] for r in rows),
                  "total": sum(r["total"] for r in rows),
                  "failed": sum(1 for r in rows if r["problems"])}
        slim = [{k: (_claims_json(v) if k == "claims" else v)
                 for k, v in r.items()
                 if k not in ("claim_rows", "effects", "authoring_errors")}
                for r in rows]
        return json.dumps({"tool": "mathema", "version": __version__,
                           "CDD_spec_version": SPEC_VERSION,
                           "functions": slim, "totals": totals}, indent=1)
    if fmt == "junit":
        import xml.sax.saxutils as sx
        cases = []
        for r in rows:
            body = ""
            if r["problems"]:
                msg = sx.escape("; ".join(r["problems"]))
                body = f'<failure message="{msg}"/>'
            cases.append(f'<testcase classname="mathema.claims" '
                         f'name="{sx.escape(r["name"])} [{r["coverage"]} checked]">'
                         f'{body}</testcase>')
        fails = sum(1 for r in rows if r["problems"])
        return ('<?xml version="1.0" encoding="utf-8"?>\n'
                f'<testsuite name="mathema claim coverage" tests="{len(rows)}" '
                f'failures="{fails}">' + "".join(cases) + "</testsuite>")
    if fmt == "github":
        lines = []
        for r in rows:
            if r["problems"]:
                lines.append(f'::error title=mathema claim check::{r["name"]}: '
                             + "; ".join(r["problems"]))
            else:
                lines.append(f'::notice title=mathema claim check::{r["name"]}: '
                             f'{r["coverage"]} claims checked')
        lines.append(_format_check(rows, "text"))
        return "\n".join(lines)
    if fmt == "md":
        out = ["| function | tier | claims checked | proven | holds "
               "| falsified | invalidated | unknown | misspecified "
               "| accepted risk | status |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            status = "FAIL: " + "; ".join(r["problems"]) if r["problems"] else "ok"
            out.append(f'| `{r["name"]}` | {r["tier"]} | {r["coverage"]} '
                       f'| {r["proven"]} | {r["holds"]} | {r["falsified"]} '
                       f'| {r["invalidated"]} '
                       f'| {r["unknown"] + r["skipped"] - r.get("misspecified", 0)} '
                       f'| {r.get("misspecified", 0)} '
                       f'| {r["accepted_risk"]} | {status} |')
        footer = ("" if all(not r["problems"] for r in rows) else
                  " A falsified claim is knowledge about the code; verify "
                  "still fails on it.")
        out.append(f"\ncdd spec v{SPEC_VERSION}.{footer}")
        return "\n".join(out)
    # text
    lines = []
    for r in rows:
        unparsed = r.get("authoring_errors") or []
        lines.extend(f"FAIL {msg}" for msg in unparsed)
        state = "FAIL" if r["problems"] else "ok"
        line = (f'{state:4} {r["name"]}: '
                f'{tier_word(r["tier"], r.get("claim_rows") or (), r.get("effects"))}; '
                f'claims {r["coverage"]} '
                f'checked ({summary_counts(r)})')
        rest = [p for p in r["problems"] if p not in unparsed]
        if rest:
            from .verify import problems_text
            line += "  <- " + problems_text(rest)
        lines.append(line)
        lines.extend(f"     hint: {h}" for h in r.get("hints", ()))
        lines.extend(f"     warning: {w}" for w in r.get("warnings", ()))
    return "\n".join(lines)


def _warn_small_pseudo_infinity() -> None:
    """Intent:
        One loud stderr line when the project-level pseudo-infinity
        (`MATHEMA_PSEUDO_INFINITY`) is below 1e100: values beyond it
        are not checked for computation, and an explicit domain for the
        variables states the same bound where a reader sees it. A value `let
        |inf| be` would refuse is left to the adjudication's own
        refusal.
    """
    import os

    from .domain import InvalidDomain
    from .records import (PSEUDO_INFINITY_ENV, PSEUDO_INFINITY_WARN_BELOW,
                          environment_pseudo_infinity)
    try:
        value = environment_pseudo_infinity()
    except InvalidDomain:
        return
    if value is not None and value < PSEUDO_INFINITY_WARN_BELOW:
        raw = os.environ.get(PSEUDO_INFINITY_ENV, "").strip()
        print(f"warning: {PSEUDO_INFINITY_ENV}={raw} is below 1e100: "
              f"values beyond {raw} are not checked for computation; a "
              f"better approach might be to set an explicit domain for "
              f"the variables (for x in [lo, hi], ...)",
              file=sys.stderr)


def cmd_check(args) -> int:
    """`mathema check`: one-off interactive verification of a single
    function (or file) against its built-in laws and any inline
    `--claim`s. Prints (or writes with `--output`) the formatted result.
    Exit code is 1 if any row had a problem (a falsified or unknown
    claim in any mode; skipped claims and unenforced domains under
    `--strict`), 2 when a declared claim does not parse (named on its
    own line while the function's other claims are checked, as in
    verify), 0 otherwise, suitable for a pre-commit check on a single
    target. A registered claim family that fails to load stops it
    before any claim is checked, with exit code 2."""
    _warn_small_pseudo_infinity()
    from . import families
    families._require_every_family()
    from .spec import foreign_grammar_warnings
    for line in foreign_grammar_warnings(getattr(args, "root", ".")):
        print(line, file=sys.stderr)
    rows = _check_rows(args)
    out = _format_check(rows, args.format)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(out + "\n")
    else:
        print(out)
    if any(r.get("authoring_errors") for r in rows):
        return 2
    return 1 if any(r["problems"] for r in rows) else 0



def _emit_json(payload: dict, output: "str | None") -> None:
    """Intent:
        One JSON exit for every machine-readable verb: the envelope
        `check --format json` established, at the same indent, written
        to `--output` when given and to stdout otherwise.
    """
    import json

    from . import SPEC_VERSION, __version__
    body = {"tool": "mathema", "version": __version__,
            "CDD_spec_version": SPEC_VERSION, **payload}
    text = json.dumps(body, indent=1, default=str)
    if output:
        with open(output, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)


def cmd_verify(args) -> int:
    """The test-runner sweep, printed: `verify.verify_project` does the
    work (freshness, re-adjudication, record refresh, the one gate);
    this command renders its lines and the run summary, and exits 1 on
    any problem, 2 when a declared claim does not parse or, before any
    key is swept, a registered claim family fails to load. The NOTE for authors: a function whose only declared
    claims live on a @claims_decorator or docstring Claims: block, with
    no prior verified record and no claims file anywhere, has no key
    the sweep can discover, the stores enumerate the population."""
    import os

    _validate_trials_scale(args.trials_scale)
    _warn_small_pseudo_infinity()
    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    _require_readable_policy("verify", root)
    if args.status is not None:
        # the fresh/stale report, adjudicating nothing (the old
        # `mathema status` verb): a TARGET value imports first, so a
        # script's own @track_claims decorators register under their
        # real dotted keys (sys.modules keeps the module alive for the
        # registry's weakrefs)
        from . import status
        if isinstance(args.status, str):
            resolve(args.status, args.root)
        text = status(args.root)
        if getattr(args, "format", "text") == "json":
            # status is a human summary string; JSON mode carries it
            # verbatim rather than inventing a second structure for it
            _emit_json({"status": text}, getattr(args, "output", None))
            return 0
        print(text)
        return 0
    from . import families
    families._require_every_family()
    from .verify import resolve_claims_file
    keys, files = [], []
    for target in args.target or []:
        path = resolve_claims_file(target, args.root)
        if path is None:
            keys.append(target)
        else:
            files.append(path)
    from ._run_scope import run_scope
    with run_scope():
        return _verify_and_print(args, keys, files)


def _verify_and_print(args, keys: list, files: list) -> int:
    """Intent:
        `cmd_verify`'s sweep over the resolved `keys` and claims
        `files`, rendered as text or JSON; returns the exit code.
    """
    from .conjecture import GRAMMAR
    from .verify import verify_project
    result = verify_project(args.root, all=args.all,
                            strict=args.strict,
                            trials_downscale=args.trials_scale,
                            only=keys or None,
                            files=files or None)
    as_json = getattr(args, "format", "text") == "json"
    if result.nothing_declared:
        if as_json:
            _emit_json({"passed": True, "nothing_declared": True,
                        "keys": [], "problems": [],
                        "totals": {"fresh": 0, "adjudicated": 0,
                                   "problems": 0, "skip_reasons": {}}},
                       getattr(args, "output", None))
            return 0
        if args.target:
            print(f"mathema: no such key under {args.root}: "
                  f"{', '.join(args.target)} (nothing to verify)")
            return 2
        print("mathema: nothing declared yet (no .mathema/verified or claim "
              f"files under {args.root})")
        return 0
    definitions = _project_definitions()
    if as_json:
        _emit_json({
            "passed": not result.problems,
            "nothing_declared": False,
            "keys": result.keys,
            "definitions": definitions,
            "problems": result.problems,
            "grammars_seen": sorted(result.grammars_seen),
            "grammar_verified_here": GRAMMAR,
            "totals": {"fresh": result.fresh,
                       "adjudicated": result.adjudicated,
                       "problems": len(result.problems),
                       "skip_reasons": _skip_reasons(result.keys)},
        }, getattr(args, "output", None))
        return _verify_exit(args, result)
    lines = [line for i, line in enumerate(result.lines)
             if getattr(args, "verbose", False) or i not in result.quiet]
    if definitions:
        # definitions are axioms, taken at face value: listed apart
        # from the verdicts and outside their counts
        lines.append("definitions (axioms, taken as stated):")
        lines.extend(f"  {d['key']}: {d['definition']} ({d['source']}; "
                     f"members: {', '.join(d['members']) or 'none'})"
                     for d in definitions)
    lines.append(f"{result.fresh} unchanged since the last run (not run again), "
                 f"{result.adjudicated} checked, "
                 f"{len(result.problems)} problem(s)")
    other_grammars = sorted(result.grammars_seen - {GRAMMAR})
    lines.append(
        f"grammars detected: "
        f"{', '.join(sorted(result.grammars_seen)) or '(none)'}; "
        f"verified by this run: {GRAMMAR}"
        + (f"; not verified here (different grammar, needs its own tool): "
           f"{', '.join(other_grammars)}" if other_grammars else ""))
    intents_line = _intents_to_accept_line(args.root)
    if intents_line:
        lines.append(intents_line)
    print("\n".join(lines))
    return _verify_exit(args, result)


def _intents_to_accept_line(root: str) -> "str | None":
    """Intent:
        One line counting the stated intents that wait on a person,
        by level, and the command that walks them; None when there are
        none. Information only, it never bears on the exit code.
    """
    from .acceptance import pending_intents
    try:
        items = pending_intents(root)
    except Exception:
        return None
    if not items:
        return None
    counts: dict = {}
    for item in items:
        counts[item["level"]] = counts.get(item["level"], 0) + 1
    plural = {"codebase": "codebases", "package": "packages",
              "module": "modules", "function": "functions"}
    parts = [f"{n} {level if n == 1 else plural[level]}"
             for level, n in counts.items()]
    total = len(items)
    return (f"{total} intent{'s' if total != 1 else ''} to accept "
            f"({', '.join(parts)}): mathema accept --intent")


def _project_definitions() -> list:
    """The records of the definition rows a project's own files state
    (its compendium and claims files), in the order they apply."""
    from .compendium import definition_records
    from .runtime_types import definitions
    return definition_records(definitions(("compendium", "claims")))


def _skip_reasons(keys: list) -> dict:
    """Intent:
        How many claims the sweep skipped, per reason: each skipped
        row counted under its `reason` code (`foreign-grammar`, ...),
        or its `blocked_by` code when it has no reason.
    """
    counts: dict = {}
    for entry in keys:
        for row in entry.get("claims") or []:
            if not str(row.get("verdict") or "").startswith("skipped"):
                continue
            reason = str(row.get("reason") or row.get("blocked_by")
                         or "skipped")
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def _verify_exit(args, result) -> int:
    """Intent:
        The verify exit code: 2 for an authoring error or a named key
        that no longer resolves to a function, 1 for any other problem,
        0 for none.
    """
    named_unresolved = args.target and any(
        k.get("why") == "unresolvable" for k in result.keys)
    if result.authoring_errors or named_unresolved:
        return 2
    return 1 if result.problems else 0


def _typed_status(ti: dict) -> str:
    if ti["params_total"] == 0:
        return "yes" if ti["return_typed"] else "no"
    if ti["params_typed"] == ti["params_total"] and ti["return_typed"]:
        return "yes"
    if ti["params_typed"] == 0 and not ti["return_typed"]:
        return "no"
    return "partial"


def _fmt_bool(v):
    return "?" if v is None else ("yes" if v else "no")


_ANSI_GREEN, _ANSI_RED, _ANSI_AMBER, _ANSI_DIM, _ANSI_RESET, _ANSI_UNDERLINE = (
    "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[2m", "\x1b[0m", "\x1b[4m")

_CONDENSE_LIMIT = 3   # audit's global_vars/global_funcs/unresolved columns:
                     # show this many names in full, then "+N others", a
                     # real function (or a loosely-scoped one) can reference
                     # a dozen module globals, and a full comma list at that
                     # point stops reading as a summary and starts reading
                     # as noise


def _ellipsize(text: str, limit: int) -> str:
    """Intent:
        Cap a free-text cell: the fixed lead survives, an overlong
        tail of names becomes an ellipsis. The full text is the deriv
        report's job (--deriv-report).
    """
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _condense_names(names: list[str]) -> str:
    """Intent:
        A narrow cell for a name list: each long name ellipsized, at
        most three shown, the rest a bare +N. The full list is the
        deriv report's job (--deriv-report), not the grid's.
    """
    if not names:
        return "-"
    shown = [n if len(n) <= 14 else n[:11] + "..."
             for n in names[:_CONDENSE_LIMIT]]
    extra = len(names) - _CONDENSE_LIMIT
    return ", ".join(shown) + (f", +{extra}" if extra > 0 else "")


def _colorize_token(padded: str, raw: str, enabled: bool,
                    col: str | None = None) -> str:
    """Wrap an already-padded cell in color when its *unpadded* value is
    exactly one of the boolean-ish tokens (`yes`/`no`/`?`) audit's own
    columns use, deliberately narrow (never a whole cell/row/reason
    string) so free-text fields stay plain, uncluttered. Color wraps the
    padded text, not the other way around, so alignment is computed on
    real visible width before any (zero-width, invisible) ANSI codes are
    added, padding first, coloring second, always."""
    if not enabled:
        return padded
    if raw == "yes":
        return _ANSI_GREEN + padded + _ANSI_RESET
    if raw == "no":
        return _ANSI_RED + padded + _ANSI_RESET
    if raw == "?":
        return _ANSI_DIM + padded + _ANSI_RESET
    if raw == "-" and col == "reason":
        # the underivable group's empty reason IS the good outcome
        # (nothing blocks a derive-route proof), green, and the
        # non-empty reasons stay plain, never red
        return _ANSI_GREEN + padded + _ANSI_RESET
    if col in ("claims", "{min_expected|actual|est_applicable}") \
            and raw.startswith("{"):
        # the claim-floor flag: red under the floor, amber at or
        # above it, deliberately never green, since without a
        # corpus nobody can say the count is ENOUGH
        parts = [p.strip() for p in raw.strip("{}").split("|")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            if int(parts[1]) < int(parts[0]):
                return _ANSI_RED + padded + _ANSI_RESET
            return _ANSI_AMBER + padded + _ANSI_RESET
    return padded


def _render_grid(col_names: list[str], group_spans: list[int],
                 data_rows: list[list[str]], color: bool,
                 group_titles: "list[str] | None" = None) -> list[str]:
    """Column-padded, group-separated (" | " within a group, " || "
    between groups), boolean-token-colored table rendering, shared by
    every audit grid (`mathema audit`'s wide table and `--docs-only`'s
    checklist grid) so alignment/coloring logic exists in exactly one
    place. Every column is padded to the widest real value it holds
    (header included, computed from the actual data, not guessed).
    Color is a further, separate, purely additive layer on top: only
    the yes/no/? tokens get wrapped (never a whole cell/row), and only
    when `color` is true, callers gate that on `sys.stdout.isatty()`/
    `NO_COLOR` themselves, since piped/captured output (every test)
    must never see escape codes."""
    cell_rows = [row for row in data_rows if not isinstance(row, str)]
    widths = [max(len(col_names[i]), max((len(row[i]) for row in cell_rows), default=0))
             for i in range(len(col_names))]

    def render(cells: list[str], header: bool = False) -> str:
        padded = [_colorize_token(cell.ljust(widths[i]), cell, color,
                                  col=col_names[i])
                 for i, cell in enumerate(cells)]
        parts, idx = [], 0
        for span in group_spans:
            parts.append(" | ".join(padded[idx:idx + span]))
            idx += span
        line = " || ".join(parts).rstrip()
        if header and color:
            line = _ANSI_UNDERLINE + line + _ANSI_RESET
        return line

    out = []
    if group_titles is not None:
        # a title row above the columns: each group's name once, over
        # its own segment, so the columns underneath can stay short
        parts, idx = [], 0
        for span, title in zip(group_spans, group_titles):
            seg = sum(widths[idx:idx + span]) + 3 * (span - 1)
            parts.append(title.ljust(seg))
            idx += span
        title_line = " || ".join(parts).rstrip()
        if title_line:
            out.append(_ANSI_UNDERLINE + title_line + _ANSI_RESET
                       if color else title_line)
    # a plain-string entry is a section line (the tree layout's
    # module/class headings), emitted as-is between the cell rows
    return out + [render(col_names, header=True)] + [
        row if isinstance(row, str) else render(row) for row in data_rows]


def _blocked_key_color(report: dict) -> str:
    """The function's own key line, colored green/amber/red for a
    branch report by how many of its individual branches are
    resolvable (declaring a domain would make them provable) versus
    structurally blocked, a raw, mechanical fact about the branch's
    own condition shape, not a judgment call. Every other blocker is
    colored uniformly (red)."""
    if report["blocker"] == "branch":
        kinds = [b["kind"] for b in report["branches"]]
        if all(k == "resolvable" for k in kinds):
            return _ANSI_GREEN
        if any(k == "resolvable" for k in kinds):
            return _ANSI_AMBER
        return _ANSI_RED
    return _ANSI_RED



def _fmt_scope_detail(r: dict) -> list[str]:
    """Intent:
        The full, unellipsized module-state view the grid's condensed
        vars/mutates cells stand in for, with the file line each name
        is used at; one deriv-report line per relationship kind.
    """
    out = []
    for label, names in (("uses module state", r.get("global_vars")),
                         ("mutates module state", r.get("mutated_globals"))):
        if not names:
            continue
        lines_by_name = _name_use_lines(r, names)
        rendered = ", ".join(
            n + (f" (line {', '.join(map(str, lines_by_name[n]))})"
                 if lines_by_name.get(n) else "")
            for n in names)
        out.append(f"    {label}: {rendered}")
    return out


def _name_use_lines(r: dict, names: list) -> dict:
    """Intent:
        File line numbers where each named global appears in the
        function body, read off a fresh parse, deriv-report only, so
        the extra walk never taxes the plain grid.
    """
    import ast as _ast
    fn = r.get("_fn")
    from .analysis import foreign_body
    if fn is None or foreign_body(fn):
        return {}
    try:
        from .analysis import get_tree
        _src, tree = get_tree(fn)
        base = fn.__code__.co_firstlineno
    except Exception:
        return {}
    wanted = set(names)
    found: dict = {}
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Name) and node.id in wanted:
            found.setdefault(node.id, [])
            line = base + node.lineno - 1
            if line not in found[node.id]:
                found[node.id].append(line)
    return {k: sorted(v)[:4] for k, v in found.items()}

def _fmt_blocked_detail(key: str, report: dict, color: bool = False) -> list[str]:
    """One derivability_report() dict -> the coded detail lines the
    audit prints for an underivable function: one line per blocking
    construct, source line plus compact code, nothing else. The full
    hint text lives in the reason-code reference and in the issue
    payload (`mathema issue <key>`), not here."""
    from .diagnostics import _blocking_constructs

    def paint(word: str, code: str) -> str:
        return f"{code}{word}{_ANSI_RESET}" if color else word

    lines = [f"  {paint(f'{key}:', _blocked_key_color(report))}"]
    constructs = _blocking_constructs(report)
    if report["blocker"] == "branch":
        # resolvable branches are worth a line too; they name the
        # parameters a domain declaration would settle
        constructs = []
        for b in report["branches"]:
            if b.get("kind") == "blocked":
                code = f"branch:{b.get('code') or 'unrecognized-shape'}"
            else:
                needs = b.get("needs_domain_for") or []
                code = ("branch:needs-domain"
                        + (f"({', '.join(needs)})" if needs else ""))
            constructs.append({"line": b.get("line"), "code": code})
    for c in constructs:
        where = f"line {c['line']}" if c.get("line") else "line ?"
        lines.append(f"    {where}  {c['code']}")
    return lines


def _fmt_rollup(label: str, stats: dict) -> str:
    # Three different denominators hide under the same "X/Y" shape here,
    # and each fragment must say which, "claimed"/"derivable"/"typed"
    # count functions out of stats["n"] (every function in this group);
    # "tested" counts functions out of only those *with* coverage data
    # (a subset of stats["n"], not stats["n"] itself, a module with
    # no coverage.json entries for it at all would otherwise misread as
    # 0/n instead of "no data"); "docs" counts docstring best-practice
    # *criteria* met, summed across functions, not a function count.
    n = stats["n"]
    parts = [f"{stats['claimed']}/{n} functions claimed"]
    if stats["derivable"] is not None:
        parts.append(f"{stats['derivable']}/{n} functions derivable")
    if stats.get("unconditional") is not None:
        parts.append(f"{stats['unconditional']}/{n} derive reads with nothing supplied")
    if stats["typed"] is not None:
        parts.append(f"{stats['typed']}/{n} functions fully typed")
    if stats["tested"] is not None:
        parts.append(f"{stats['tested'][0]}/{stats['tested'][1]} functions "
                     "test-covered (of those with coverage data)")
    if stats["docs"] is not None:
        parts.append(f"{stats['docs'][0]}/{stats['docs'][1]} docstring "
                     "criteria met")
    return f"  {label}: " + ", ".join(parts)


def _warn_skipped_submodules(skipped: list) -> None:
    """Intent:
        A package walk skips any submodule that fails to import. Print
        those to stderr so a partial result (or an empty one) is never a
        silent mystery, the user sees exactly which submodules were not
        scanned and why.
    """
    for name, err in skipped:
        print(f"mathema: skipped submodule {name} (could not import: {err})",
              file=sys.stderr)


def _report_no_functions(targets, skipped: list) -> None:
    """Intent:
        Print the empty-result message with actionable hints, so "no
        functions found" is a diagnosis, not a dead end. A skipped
        submodule is the single likeliest cause and is named first.
    """
    print(f"mathema audit: no functions found under {', '.join(targets)}")
    if skipped:
        print("  the likeliest cause is above: "
              f"{len(skipped)} submodule(s) failed to import and were "
              "skipped, so any functions defined in them were never seen. "
              "Fix the import (a missing dependency, or the package not "
              "installed) and re-run.")
        return
    print("  things to check:")
    print("  1. the target is an importable dotted name (`mypkg` or "
          "`mypkg.submodule`), not a path. `mathema check` is the one that "
          "takes `file.py:function`.")
    print("  2. audit counts functions defined in the target, not names "
          "imported or re-exported into it (those are attributed to the "
          "module that defines them, so audit that module or the whole "
          "package instead).")
    print("  3. a function wrapped by a decorator into a non-function object "
          "(a class instance, a partial, a jitted/vectorized callable) is "
          "not counted. Only plain functions and a class's own methods are.")


def cmd_audit(args) -> int:
    """Population-level report: every function mathema can find under
    the given targets, whether it's claimed at all (any surface), whether
    it's liftable for a *derive-route* proof specifically (probe-route
    claims are viable regardless, see inventory.purity_reason()), and,
    if a coverage.py report already exists, test-covered. Distinct
    from `check`'s per-function "claims X/Y adjudicated": this surfaces
    functions with *zero* claims, which the declared/verified store alone
    can never show.

    `--exclude` (see audit.AUDIT_ANALYSES) skips an analysis
    entirely, not just hides its column, for functions/callers that
    don't want it computed at all (a judgment-laden one like docstring
    quality, or an expensive one on a very large sweep).

    `--docs` switches the whole report to a per-function checkbox
    breakdown of just the docs criteria (the quality checklist and the
    docsync schema, both) instead of the wide table; see
    cmd_audit_docs_only()."""
    import os

    from .audit import AUDIT_ANALYSES, audit_rows, docs_only_rows
    from .inventory import suggest_coverage_command

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)

    if args.index:
        # the global index record (the old `mathema index` verb): every
        # discovered key with its source file/line, marked verified
        # where a record exists, written to .mathema/index.yaml
        from .audit import build_index, write_index
        index = build_index(args.target, root=args.root)
        n_funcs = sum(len(m["functions"]) for m in index["modules"])
        n_verified = sum(1 for m in index["modules"]
                         for f in m["functions"] if f["verified"])
        path = write_index(args.target, root=args.root)
        color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
        for m in index["modules"]:
            intent = m.get("intent") or {}
            text = (intent.get("text") or "").strip() if isinstance(intent, dict) else ""
            print(f"\n{m['name']}" + (f" ({text})" if text else ""))
            cols = ["key", "span", "verified"]
            data = [[f["key"], f.get("span") or "-",
                     "yes" if f.get("verified") else "no"]
                    for f in m["functions"]]
            for line in _render_grid(cols, [len(cols)], data, color):
                print("  " + line)
        print(f"\n{len(index['modules'])} module(s), {n_funcs} function(s), "
              f"{n_verified} verified -> {path}")
        return 0

    exclude = frozenset(n for item in (args.exclude or [])
                        for n in item.split(","))
    if args.docs:
        # a dedicated, smaller sweep, nothing else is discovered or
        # computed, and audit_rows()'s flattened row shape
        # (score/applicable/conforms/errors only) has already thrown away
        # the per-criterion detail (.intent/.claims/.symbols_*) a checkbox
        # breakdown needs, so this doesn't reuse audit_rows() at all.
        rows = docs_only_rows(args.target, root=args.root,
                              mathema_docs=True)
        if not rows:
            _report_no_functions(args.target, [])
            return 0
        return _cmd_audit_docs_only(rows)

    unknown = exclude - AUDIT_ANALYSES
    if unknown:
        _bad_argument(f"mathema audit: unknown --exclude {sorted(unknown)}; "
                      f"choose from {sorted(AUDIT_ANALYSES)}")
    compact_cols = None
    if args.compact or args.cols or getattr(args, "filter", None):
        # the speed half of column selection: analyses no chosen
        # column needs are excluded from the sweep itself
        from .audit import COMPACT_DEFAULT_COLS, exclude_for_cols
        compact_cols = ([c for item in (args.cols or [])
                         for c in item.split(",")]
                        or list(COMPACT_DEFAULT_COLS))
        derived = exclude_for_cols(compact_cols,
                                   filters=getattr(args, "filter", None))
        exclude = exclude | derived

    skipped: list = []
    rows = audit_rows(args.target, root=args.root, exclude=exclude,
                      skipped=skipped)
    _warn_skipped_submodules(skipped)
    if not rows:
        _report_no_functions(args.target, skipped)
        return 0

    if compact_cols is not None:
        # the column-oriented agent shape (also what the MCP audit tool
        # returns): column names once, shared key prefix factored out,
        # raw values with JSON null for missing, the resolved column
        # selection is echoed back in "cols"
        import json

        from .audit import compact_audit, filter_rows
        try:
            if getattr(args, "filter", None):
                rows = filter_rows(
                    rows, [t for item in args.filter
                           for t in item.split(",")])
            compact = compact_audit(rows, compact_cols)
        except ValueError as e:
            _bad_argument(f"mathema audit: {e}")
        print(json.dumps(compact, separators=(",", ":")))
        return 0

    # Column-driven, not hand-assembled per row, and grouped, not one
    # flat list: `key` always leads (identity, not an analysis, never
    # excludable), then related columns sit together, derivability,
    # signature quality, scope hygiene, structure, testing, docs, with
    # " | " within a group and " || " between groups, so the grouping is
    # visible in the output itself, not just in this list's ordering.
    # Every column is real, structured data (never concatenated prose),
    # so a row always splits into the same field count/order regardless
    # of which analyses --exclude removes.
    from .docstring import claims_triplet
    from .reason_codes import blocked_code
    compress = not args.one_line

    def _names_cell(names):
        if compress:
            return _condense_names(names)
        return ", ".join(names) if names else "-"
    groups = [
        # floor | actual | expected: the least this shape gives you to
        # state, what it states, and what a function of this shape
        # typically carries. The last needs a corpus and reads "-".
        (None, [("claims", lambda r: claims_triplet(
            r["claim_floor"], r["n_claims"], None))]),
        # the blocker no longer implies the answer: a branch:needs-domain
        # row is blocked unconditionally and derivable all the same,
        # once a claim declares the domain that prunes the branch. So
        # the flag comes back, beside the reason it used to be inferred
        # from.
        ("derivable", [
            ("derives", lambda r: "-" if r["derivable"] is None
             else ("yes" if r["derivable"] else "no")),
            ("cx", lambda r: "?" if not r["complexity"] else str(r["complexity"]["cyclomatic"])),
            ("reason", lambda r: (_ellipsize(r["purity_reason"], 36)
                                  if compress else r["purity_reason"])
             if (r["pure"] is False and r["purity_reason"]) else "-"),
            ("code", lambda r: blocked_code(r["blocked_report"]) or "-"),
        ]),
        ("typing", [
            ("typed", lambda r: "?" if r["typing"] is None else _typed_status(r["typing"])),
            ("finite_domain", lambda r: "-" if not r["typing"] else (
                "; ".join(f"{p} in {{{', '.join(repr(v) for v in vs)}}}"
                         for p, vs in r["typing"]["finite_domains"].items()) or "-")),
        ]),
        ("scope", [
            # no boolean summary token here on purpose, a single "globals:
            # yes/no" conflated a real risk (a global *variable*'s hidden
            # state) with an ordinary sibling function/class/module
            # reference (not a risk at all), and the shared yes=green/
            # no=red colorer had the risk column backwards regardless
            # (yes should read as the bad outcome here, not the good one).
            # Three plain columns instead, same "-" when empty everything
            # else in this table already uses (structure, blocked).
            ("vars", lambda r: _names_cell(r["global_vars"])),
            # writing module state is a stronger relationship than reading
            # it: this function is why someone else's answer changed
            ("mutates", lambda r: _names_cell(r["mutated_globals"])),
            ("funcs", lambda r: _names_cell(r["global_funcs"])),
            ("unresolved", lambda r: _names_cell(r["unresolved"])),
        ]),
        ("tested", [("tested", lambda r: r["test_covered"] or "?")]),
        # a locked function's body cannot change until a human unlocks:
        # the guarantee column, showing who pinned it
        ("locked", [("locked", lambda r: "-" if not r.get("locked")
                     else "yes" + (f" ({r['locked']['by']})"
                                   if r["locked"].get("by") else ""))]),
        ("docs", [
            ("quality", lambda r: "-" if not r["docs"]
             else f"{r['docs']['score']}/{r['docs']['applicable']}"),
        ]),
    ]
    if compress and not any(r["unresolved"] for r in rows):
        # a clean population doesn't pay for the column; --one-line
        # (the fully expanded table) always keeps it
        for analysis, cols in groups:
            if analysis == "scope":
                cols[:] = [c for c in cols if c[0] != "unresolved"]
    if compress and not any(r.get("locked") for r in rows):
        # same rule: a project with no locks doesn't pay for the column
        groups = [(a, c) for a, c in groups if a != "locked"]
    groups = [(analysis, cols) for analysis, cols in groups if analysis not in exclude]
    if "docsync" not in exclude:
        groups.append(("docsync", [("docsync", lambda r: "-" if not r["docsync"]
                      else f"{r['docsync']['percent']}%")]))

    # stdout.isatty() correctly reports False when piped/captured (every
    # test runs via subprocess with captured output), so color is never
    # on when a test could see the escape codes; NO_COLOR is the
    # standard opt-out convention, https://no-color.org.
    col_names = ["key", "span"] + [name for _, cols in groups for name, _ in cols]
    group_spans = [2] + [len(cols) for _, cols in groups]
    # the scope analysis reads as "globals" to a person, what state
    # outside its own parameters this function touches
    _titles = {"derivable": "derive route", "typing": "typing",
               "scope": "globals", "docs": "docs"}
    group_titles = [""] + [_titles.get(analysis or "", "")
                           for analysis, _ in groups]
    color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None

    def _cells(r):
        return [fn(r) for _, cols in groups for name, fn in cols]

    if args.one_line:
        data_rows = [[r["key"], r["span"] or "-"] + _cells(r)
                     for r in rows]
    else:
        # the tree layout: one line for the module, one per enclosing
        # class, and each function indented under its own scope;
        # the key column carries only the leaf name, so the grid loses
        # the repeated dotted prefix's whole width
        data_rows = []
        seen_scopes: list = []
        root_pkg = None
        # grouped by module first, so a top-level function sorting
        # after a submodule's dotted keys can't split its module's
        # block in two
        for r in sorted(rows, key=lambda r: (r["module"] or "", r["key"])):
            module = r["module"] or ""
            qual = r["key"][len(module) + 1:] if r["key"].startswith(
                module + ".") else r["key"]
            parts = qual.split(".")
            scopes = [module] + parts[:-1]
            for depth, scope in enumerate(scopes):
                if seen_scopes[:depth + 1] != scopes[:depth + 1]:
                    if depth == 0:
                        # only the package root prints bare; every
                        # other line carries a leading dot, the
                        # nesting is a dotted-name continuation
                        # ("arbital", then ".datasets", " .OrbitSystem")
                        seg0 = scope.split(".", 1)[0]
                        if root_pkg != seg0:
                            root_pkg = seg0
                            text = scope
                        else:
                            text = scope[len(seg0):]
                    else:
                        text = "." + scope
                    data_rows.append(" " * depth + text)
                    seen_scopes = scopes[:depth + 1]
            data_rows.append([" " * len(scopes) + "." + parts[-1],
                              r["span"] or "-"] + _cells(r))
    lines = _render_grid(col_names, group_spans, data_rows, color,
                         group_titles=group_titles)

    n = len(rows)
    summary = [f"{sum(1 for r in rows if r['claimed'])}/{n} claimed"]
    n_locked = sum(1 for r in rows if r.get("locked"))
    if n_locked:
        summary.append(f"{n_locked} locked")
    if "derivable" not in exclude:
        # what the derive route can do here, given the domain the
        # signature, docstring and claims declare, the question a
        # reader is asking. `unconditional` follows it as the narrower
        # fact about the code alone, never as the headline: reporting
        # only that understated provability badly enough that a real
        # repository read 2/75 while carrying derive-route proofs.
        summary.append(f"{sum(1 for r in rows if r['derivable'])}/{n} "
                       "derivable")
        summary.append(f"{sum(1 for r in rows if r['unconditional'])}/{n} "
                       "derive reads with nothing supplied")
    if "typing" not in exclude:
        summary.append(f"{sum(1 for r in rows if _typed_status(r['typing']) == 'yes')}"
                       f"/{n} fully typed")
    if "docs" not in exclude:
        scored = [r["docs"] for r in rows if r["docs"] and r["docs"]["applicable"]]
        if scored:
            summary.append(f"{sum(d['score'] for d in scored)}/"
                           f"{sum(d['applicable'] for d in scored)} docstring "
                           "quality criteria met")
    if "tested" not in exclude:
        tested = [r["test_covered"] == "yes" for r in rows
                  if r["test_covered"] in ("yes", "no")]
        outdated = sum(1 for r in rows if r["test_covered"] == "outdated")
        if tested or outdated:
            line = f"{sum(tested)}/{len(tested)} test-covered"
            if outdated:
                line += (f" ({outdated} outdated, source changed "
                         "after the coverage report)")
            summary.append(line)
        else:
            suggestion = suggest_coverage_command(args.root)
            summary.append("no coverage.json/.coverage report found" + (
                f" (try `{suggestion}`)" if suggestion else ""))
    tagged = [r for r in rows if r["concepts"]]
    if tagged:
        distinct = {c for r in tagged for c in r["concepts"]}
        summary.append(f"{len(distinct)} concept(s) across "
                       f"{len(tagged)} function(s)")
    if "scope" not in exclude:
        # global_funcs excluded from this count, see the "scope"
        # column group above: a sibling function/class/module reference
        # isn't the "depends on hidden state" risk this line reports on.
        scoped = sum(1 for r in rows if r["global_vars"] or r["unresolved"])
        if scoped:
            summary.append(f"{scoped}/{n} depend on state outside their own "
                           "parameters (see the global_vars/unresolved columns)")
    if "docsync" not in exclude:
        scored = [r["docsync"] for r in rows if r["docsync"]]
        if scored:
            summary.append(f"mean docsync "
                           f"{round(sum(d['percent'] for d in scored) / len(scored))}%")
    lines.append("\n" + ", ".join(summary) + ".")
    if "derivable" not in exclude:
        lines.append("`derives` is what the derive route can do here, given the "
                     "domain the signature, docstring and claims declare. The "
                     "reason/code cells describe what derive reads with nothing "
                     "supplied, so a branch:needs-domain row "
                     "reads blocked there and derives all the same, once a claim "
                     "declares the domain that prunes the branch. Neither is a "
                     "ceiling: a probe claim can still be written and "
                     "checked for every function here.")

    blocked_rows = [r for r in rows if r["blocked_report"] is not None]
    if blocked_rows and "derivable" not in exclude and args.deriv_report:
        lines.append("\nunderivable functions:")
        for r in blocked_rows:
            lines.extend(_fmt_blocked_detail(r["key"], r["blocked_report"],
                                             color))
            lines.extend(_fmt_scope_detail(r))
        lines.append("codes explained: the reason-code reference in the "
                     "docs, or `mathema describe --issue <key>` for the full details")
    if args.deriv_report and "scope" not in exclude:
        scoped = [r for r in rows if (r["global_vars"] or r["mutated_globals"])
                  and r["blocked_report"] is None]
        if scoped:
            lines.append("\nmodule-state detail:")
            for r in scoped:
                lines.append(f"  {r['key']}:")
                lines.extend(_fmt_scope_detail(r))

    from .audit import rollup_by_module, rollup_by_target

    by_module = rollup_by_module(rows)
    if len(by_module) > 1:
        lines.append("\nby module:")
        lines.extend(_fmt_rollup(module, stats)
                     for module, stats in sorted(by_module.items()))
    by_target = rollup_by_target(rows, args.target)
    if len(by_target) > 1:
        lines.append("\nby package:")
        lines.extend(_fmt_rollup(target, stats) for target, stats in by_target.items())
    print("\n".join(lines))
    return 0


def _docs_yn(value: bool | None) -> str:
    """yes/no/`-`, like _fmt_bool(), but `None` renders `-` (not
    applicable to this function at all) rather than `?` (applicable but
    unknown), the distinction audit's docs-only grid needs since e.g.
    `documents_return` is genuinely `None` for a function that returns
    nothing, not an unresolved question mark."""
    return "-" if value is None else _fmt_bool(value)


def _cmd_audit_docs_only(rows: list[dict]) -> int:
    """`mathema audit --docs`' report: a colored grid, one row per
    function, for the loose `docs` checklist, same rendering
    (_render_grid()) as the wide `mathema audit` table, not the
    block-per-function text dump this replaced. A
    **second, independent** grid follows for the docsync
    score (docstring.docstring_sync()), printed separately, not as
    more columns appended to the same row, since it isn't "stricter
    docs" the way that would imply: it measures how well the docstring
    stays in sync with the code's own structure and its verified spec
    record, a genuinely different question from the quality checklist."""
    import os

    from .docstring import claims_triplet

    color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    n = len(rows)

    docs_groups = [
        ("docs", [
            ("has_docstring", lambda r: _fmt_bool(r["docs"]["has_docstring"])),
            ("has_summary", lambda r: "-" if not r["docs"]["has_docstring"]
             else _fmt_bool(r["docs"]["has_summary"])),
            ("params", lambda r: "-" if not r["docs"]["params_total"]
             else f"{r['docs']['params_documented']}/{r['docs']['params_total']}"),
            ("returns", lambda r: _docs_yn(r["docs"]["documents_return"])),
            ("raises", lambda r: "-" if not r["docs"]["raises_total"]
             else f"{r['docs']['raises_documented']}/{r['docs']['raises_total']}"),
            ("quality_ratio", lambda r: f"{r['docs']['score']}/{r['docs']['applicable']}"),
            # claims and tags close the row together: neither is part
            # of the quality score the way the presence checks are
            ("claims", lambda r: "-" if not r["docs"].get("has_claims_block")
             else f"{r['docs']['claims_parsed']} parsed"),
            ("concepts/tags", lambda r: str(len(r.get("concepts") or []))
             if r.get("concepts") else "-"),
        ]),
    ]
    docs_col_names = ["key"] + [name for _, cols in docs_groups for name, _ in cols]
    docs_group_spans = [1] + [len(cols) for _, cols in docs_groups]
    docs_data_rows = [[r["key"]] + [fn(r) for _, cols in docs_groups for name, fn in cols]
                      for r in rows]
    lines = ["quality:"]
    lines.extend(_render_grid(docs_col_names, docs_group_spans, docs_data_rows, color))

    docs_scored = [r["docs"] for r in rows if r["docs"]["applicable"]]
    docs_summary = (f"{sum(d['score'] for d in docs_scored)}/"
                    f"{sum(d['applicable'] for d in docs_scored)} docstring "
                    "quality criteria met")
    lines.append("\n" + docs_summary + f" ({n} function{'s' if n != 1 else ''}).")

    sync_groups = [
        ("intent", [
            ("intent", lambda r: _fmt_bool(bool(r["sync"].parsed.intent))),
            ("notes", lambda r: "present" if r["sync"].parsed.notes else "-"),
            ("claims", lambda r: "-" if not r["sync"].parsed.claims
             else f"{len(r['sync'].parsed.claims)} parsed"),
            ("{min_expected|actual|est_applicable}", lambda r: claims_triplet(
                r['sync'].claims_floor, r['sync'].claims_actual,
                r['sync'].claims_expected)),
        ]),
        ("domain", [
            ("domain_declared", lambda r: "-" if not r["sync"].domain_declarable
             else f"{r['sync'].domain_declared}/{r['sync'].domain_declarable}"),
            ("enforced", lambda r: "-" if r["sync"].domain_enforced is None
             else _fmt_bool(r["sync"].domain_enforced)),
        ]),
        ("raises", [
            ("raises_declared", lambda r: "-" if not r["sync"].raises_total
             else f"{r['sync'].raises_covered}/{r['sync'].raises_total}"),
        ]),
        ("typing", [
            ("params_typed", lambda r: "-" if not r["sync"].params_typeable
             else f"{r['sync'].params_typed}/{r['sync'].params_typeable}"),
            ("return_typed", lambda r: "-" if r["sync"].return_typed is None
             else _fmt_bool(r["sync"].return_typed)),
        ]),
        ("callees", [
            ("callees_doc_quality", lambda r: "-" if not r["sync"].callee_funcs_total
             else f"{r['sync'].callee_funcs_documented}/{r['sync'].callee_funcs_total}"),
            # the mean of the callees' own shallow sync percentages,
            # a callee with a weak docsync shows through here
            ("callees_docsync", lambda r: "-"
             if r["sync"].callee_sync_percent is None
             else f"{r['sync'].callee_sync_percent}%"),
        ]),
        ("sync_score", [
            ("sync_score", lambda r: f"{r['sync'].percent}%"),
        ]),
    ]
    sync_col_names = ["key"] + [name for _, cols in sync_groups for name, _ in cols]
    sync_group_spans = [1] + [len(cols) for _, cols in sync_groups]
    sync_data_rows = [[r["key"]] + [fn(r) for _, cols in sync_groups for name, fn in cols]
                      for r in rows]
    sync_lines = _render_grid(sync_col_names, sync_group_spans, sync_data_rows, color)

    m_scored = [r["sync"] for r in rows if r["sync"].applicable]
    sync_summary = (f"mean docsync "
                    f"{round(sum(m.percent for m in m_scored) / len(m_scored))}% "
                    "(how much of what each function does is surfaced "
                    "as context)")
    lines.append("\ndocsync:")
    lines.extend(sync_lines)
    lines.append("\n" + sync_summary + f" ({n} function{'s' if n != 1 else ''}).")

    print("\n".join(lines))
    return 0


_RECORD_ATTR = "/.mathema/verified/**/*.yaml linguist-generated"
_GITATTRIBUTES_BLOCK = (
    "# mathema verified records are machine-generated evidence: collapse\n"
    "# them in diffs by default and keep them out of language stats. They\n"
    "# stay reviewable (expandable), and `mathema review` shows the\n"
    "# claim-level changes.\n"
    f"{_RECORD_ATTR}\n"
)
_MATHEMA_GITIGNORE = (
    "# Regenerated from the code or local-only, so not committed. The\n"
    "# verified records, meta (locks/policy) and badges are the evidence\n"
    "# and config, and are committed.\n"
    "/declared/\n"
    "/issues/\n"
    "/cache/\n"
)


def _scaffold_git_files(root: str) -> list:
    """Write the git ergonomics for a tracked store, idempotently: the
    record `linguist-generated` marker into the repo's `.gitattributes`
    (appended if the file exists, created otherwise), and a
    `.mathema/.gitignore` that keeps regenerated/local-only subdirs out of
    the commit, or the lines an existing one lacks. Returns the paths
    written or amended; skips whatever is already in place."""
    import os
    written = []
    ga = os.path.join(root, ".gitattributes")
    existing = ""
    if os.path.exists(ga):
        with open(ga) as fh:
            existing = fh.read()
    if _RECORD_ATTR not in existing:
        with open(ga, "a") as fh:
            if existing and not existing.endswith("\n"):
                fh.write("\n")
            fh.write(("\n" if existing.strip() else "") + _GITATTRIBUTES_BLOCK)
        written.append(ga)
    gi = os.path.join(root, ".mathema", ".gitignore")
    if not os.path.exists(gi):
        os.makedirs(os.path.dirname(gi), exist_ok=True)
        with open(gi, "w") as fh:
            fh.write(_MATHEMA_GITIGNORE)
        written.append(gi)
    else:
        with open(gi) as fh:
            current = fh.read()
        have = {line.strip() for line in current.splitlines()}
        missing = [line for line in _MATHEMA_GITIGNORE.splitlines()
                   if line.startswith("/") and line not in have]
        if missing:
            with open(gi, "a") as fh:
                if current and not current.endswith("\n"):
                    fh.write("\n")
                fh.write("\n".join(missing) + "\n")
            written.append(gi)
    return written


# the CI gate fragments `mathema init --ci` scaffolds: the verify gate
# an adopting repository would otherwise write from scratch. Written
# only where absent, never overwritten; a scaffolded workflow is the
# adopter's file to edit from then on.
_CI_FILES = {
    "github": (".github/workflows/mathema-verify.yml", """\
# mathema verify is the CI gate over the committed .mathema/ store: it
# checks again whatever changed and gates the result. verify is
# strict by default, which fails a falsified claim, an open unknown
# one, and also a claim that could not be checked at all (an unreachable
# surface, an unsupported shape). Most stores have some of the last
# kind at first, so expect the first run to be red and to tell you
# exactly which claims it means. Accepted risk passes in both modes.
# Add --lenient to report those unverifiable claims without failing, and keep
# strict for falsified and unknown, once you have decided each one is
# understood. Exit codes: 0 clean, 1 gate failure, 2 broken invocation
# or store, so a failing gate is distinguishable from a broken job
# without parsing any output.
name: mathema
on:
  push:
    branches: [main]
  pull_request:

jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      # your project must import for its claims to adjudicate; adjust
      # this line to however your project installs
      - run: pip install -e . mathema
      - run: mathema verify --root .
      # optional: the claim-level delta since the base, for a PR comment
      # - run: mathema review --format json --output review.json
"""),
    "gitlab": (".gitlab-ci.mathema.yml", """\
# mathema verify is the CI gate over the committed .mathema/ store.
# verify is strict by default: it fails a falsified claim, an open
# unknown one, and a claim that could not be checked at all, so expect
# the first run to be red and to name them. Add --lenient to stop the
# unverifiable ones failing the gate once each is understood.
# Include this from your own .gitlab-ci.yml:
#   include:
#     - local: .gitlab-ci.mathema.yml
mathema-verify:
  image: python:3.12
  script:
    # your project must import for its claims to adjudicate; adjust
    # the install line to however your project installs
    - pip install -e . mathema
    - mathema verify --root .
"""),
}


def _scaffold_ci(root: str, provider: str) -> int:
    """Write the named provider's verify-gate CI fragment, only where
    absent, and say what happened. A file already present is the
    adopter's own and is never touched."""
    rel, body = _CI_FILES[provider]
    path = os.path.join(root, rel)
    if os.path.exists(path):
        print(f"mathema init: CI gate already in place ({rel})")
        return 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write(body)
    print(f"mathema init: scaffolded the CI gate:\n  {rel}")
    if provider == "gitlab":
        print("  include it from your .gitlab-ci.yml:\n"
              "    include:\n      - local: .gitlab-ci.mathema.yml")
    return 0


# the mathema-agents skills repo: agent-facing setup (skills + per-tool
# adapters), fetched only when `mathema init --agents` explicitly asks
_AGENTS_URL = "https://github.com/tetrionlabs/mathema-agents.git"
# where each tool reads its config, and which pre-rendered subtree of the
# clone to copy there. `skills/` is vendored to the value in [0]; the pairs
# in [1] copy (clone-relative -> project-relative) the tool's own adapter
_AGENT_TOOLS = {
    "claude":   (".claude/skills", []),
    "codex":    ("skills", [("dist/AGENTS.md", "AGENTS.md")]),
    "gemini":   ("skills", [("dist/GEMINI.md", "GEMINI.md")]),
    "cursor":   ("skills", [("dist/.cursor/rules", ".cursor/rules")]),
    "copilot":  ("skills", [("dist/.github/copilot-instructions.md",
                             ".github/copilot-instructions.md")]),
    "windsurf": ("skills", [("dist/.windsurf/rules", ".windsurf/rules")]),
    "cline":    ("skills", [("dist/.clinerules", ".clinerules")]),
}
_TOOL_ALIASES = {"zed": "codex", "aider": "codex", "jules": "codex",
                 "agents": "codex", "roo": "cline"}
# a project already using a tool keeps this marker; detection lets bare
# `--agents` pick the one tool in use (order breaks ties toward none)
_AGENT_MARKERS = [(".claude", "claude"), (".cursor", "cursor"),
                  (".windsurf", "windsurf"), (".clinerules", "cline"),
                  (".github/copilot-instructions.md", "copilot"),
                  ("AGENTS.md", "codex"), ("GEMINI.md", "gemini")]
# tool -> where its adapter lives, for the manual-setup hint
_ADAPTER_HINT = [("Claude Code", "skills/ (or .claude/skills/)"),
                 ("Codex / Zed / Aider / Jules", "AGENTS.md"),
                 ("Gemini CLI", "GEMINI.md"), ("Cursor", ".cursor/rules/"),
                 ("GitHub Copilot", ".github/copilot-instructions.md"),
                 ("Windsurf", ".windsurf/rules/"), ("Cline / Roo",
                                                     ".clinerules/")]


def _detect_agent_tool(root: str) -> "str | None":
    """The single agent tool a project already uses, read off the config
    it keeps, or None when none or several match (the caller then vendors
    tool-neutrally rather than guessing)."""
    seen = []
    for marker, tool in _AGENT_MARKERS:
        if os.path.exists(os.path.join(root, marker)) and tool not in seen:
            seen.append(tool)
    return seen[0] if len(seen) == 1 else None


def _vendor_copy(src: str, dst: str, force: bool,
                 copied: list, skipped: list) -> None:
    """Copy a file, or a directory's files recursively, from `src` to
    `dst`, skipping any destination file already present unless `force`.
    Records each real path into `copied` or `skipped`."""
    import shutil
    if os.path.isdir(src):
        for name in sorted(os.listdir(src)):
            _vendor_copy(os.path.join(src, name), os.path.join(dst, name),
                         force, copied, skipped)
        return
    if os.path.exists(dst) and not force:
        skipped.append(dst)
        return
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(dst)


def _agents_manual_hint(url: str) -> str:
    """The one-screen manual-setup fallback: vendor the skills and copy
    the adapter your tool reads, with the source repository named."""
    rows = "\n".join(f"    {tool:<28} {dest}" for tool, dest in _ADAPTER_HINT)
    return ("  Set them up by hand: clone the repo, copy its skills/ into "
            "your\n  project, and copy the one adapter your tool reads:\n"
            f"{rows}\n  Source: {url}")


def _agents_line_ref() -> str:
    """Intent:
        The skills ref matching this mathema's minor line, `v0.6` for
        any 0.6.x. The skills describe a tool surface (names, the
        verdict and acceptance vocabularies, the grammar, the badge
        artifacts) that moves on minors, so the repository carries one
        branch per line and the running version picks its own.
    Notes:
        Empty when the version does not read as `major.minor`, which
        leaves the caller on the default branch.
    """
    from . import __version__

    parts = str(__version__).split(".")
    if len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return ""
    return f"v{parts[0]}.{parts[1]}"


def _agents_source_note(used: "str | None", fell_back: bool,
                        wanted: "str | None") -> str:
    """Intent:
        One line naming which ref the vendored skills came from, so a
        fallback is visible rather than silent: the resolved ref is
        never left for the reader to infer from the files.
    """
    from . import __version__

    if used:
        return f"{used}, matching mathema {__version__}"
    if fell_back:
        return (f"its default branch: the skills repository has no {wanted} "
                f"branch for mathema {__version__} yet, and the default "
                f"branch tracks the newest line")
    return "its default branch"


def _vendor_agents(root: str, tool_arg: str, url: "str | None",
                   ref: "str | None", force: bool) -> int:
    """Intent:
        Vendor the mathema-agents skills (and the right per-tool
        adapter) into `root`. Clones the repo shallow into a temp dir,
        copies only what the resolved tool needs, cleans up, and prints
        one clear message for the outcome. Fetch failures fall back to
        the manual hint and still exit 0: init's own scaffolding
        succeeded, and the network is a best-effort extra.
    """
    import shutil
    import tempfile

    from .fetch import REASONS, clone_repo

    url = url or os.environ.get("MATHEMA_AGENTS_URL") or _AGENTS_URL
    tool = _detect_agent_tool(root) if tool_arg == "auto" \
        else _TOOL_ALIASES.get(tool_arg, tool_arg)

    # an explicit --agents-ref is honoured exactly: a pin that cannot be
    # served is worth failing on, never worth substituting. Only the ref
    # derived from this mathema's own line falls back, because a line
    # branch may not exist yet
    pinned = ref is not None
    wanted = ref if pinned else (_agents_line_ref() or None)

    tmp = tempfile.mkdtemp(prefix="mathema-agents-")
    try:
        clone = os.path.join(tmp, "repo")
        res = clone_repo(url, clone, ref=wanted)
        used, fell_back = wanted, False
        if not res.ok and not pinned and wanted:
            clone = os.path.join(tmp, "default")
            res = clone_repo(url, clone, ref=None)
            used, fell_back = None, True
        if not res.ok:
            print(f"mathema init: could not fetch the agent skills: "
                  f"{REASONS.get(res.reason, res.reason)}.")
            if pinned:
                print(f"  ref asked for: {ref}")
            print(_agents_manual_hint(url))
            return 0
        skills_dest, adapters = _AGENT_TOOLS.get(tool, ("skills", []))
        copied: list = []
        skipped: list = []
        _vendor_copy(os.path.join(clone, "skills"),
                     os.path.join(root, skills_dest), force, copied, skipped)
        for src_rel, dst_rel in adapters:
            src = os.path.join(clone, src_rel)
            if os.path.exists(src):
                _vendor_copy(src, os.path.join(root, dst_rel), force,
                             copied, skipped)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    label = tool or "your project (tool-neutral)"
    if copied:
        rels = sorted(os.path.relpath(p, root) for p in copied)
        print(f"mathema init: vendored mathema-agents skills for {label}:\n  "
              + "\n  ".join(rels))
        print(f"  from {_agents_source_note(used, fell_back, wanted)}")
    else:
        print(f"mathema init: mathema-agents skills for {label} already in "
              "place")
    if skipped and not force:
        print(f"  ({len(skipped)} file(s) already present, left as they are; "
              "--force to overwrite)")
    if tool is None:
        print(_agents_manual_hint(url))
    return 0


def cmd_init(args) -> int:
    """Scaffold the git ergonomics for a tracked `.mathema/` store, and,
    for any targets, a bare declared entry (`claims: []`) for every
    unclaimed function under them. Additive and idempotent: the git
    files are written only where absent, and a stub never touches a
    function that already has a claim on any surface."""
    import os

    from .audit import write_stubs

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    for target in args.target or []:
        # every target resolves before anything is written
        resolve(target, args.root)
    git_written = _scaffold_git_files(root)
    if git_written:
        print("mathema init: scaffolded git files:\n  "
              + "\n  ".join(os.path.relpath(p, root) for p in git_written))
    else:
        print("mathema init: git files already in place")
    stub_written: list = []
    if args.target:
        stub_written = write_stubs(args.target, root=args.root)
        if stub_written:
            print("mathema init: wrote stub entries to:\n  "
                  + "\n  ".join(stub_written))
        else:
            print("mathema init: no stubs needed, every discovered function "
                  "already has a claim, or none were found")
    ci_requested = getattr(args, "ci", None) is not None
    if ci_requested:
        _scaffold_ci(root, args.ci)
    if getattr(args, "agents", None) is not None:
        return _vendor_agents(root, args.agents,
                              getattr(args, "agents_url", None),
                              getattr(args, "agents_ref", None),
                              getattr(args, "force", False))
    if not git_written and not stub_written and not ci_requested:
        print("mathema init: nothing to do")
    return 0


def cmd_review(args) -> int:
    """`mathema review [<ref>]`: the claim-level delta of the verified
    store between a base git ref (default HEAD) and the working tree, the
    reviewer-facing counterpart to a raw YAML diff. `--format json` emits
    it for a CI job to post as a PR comment."""
    import os

    from .review import UnknownRef, render, review

    root = os.path.abspath(args.root)
    try:
        result = review(root, ref=args.ref)
    except UnknownRef as e:
        print(f"mathema: {e}", file=sys.stderr)
        return 2
    if getattr(args, "format", "text") == "json":
        _emit_json(result, getattr(args, "output", None))
        return 0
    text = render(result)
    if getattr(args, "output", None):
        with open(args.output, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


_TIER_BY_NUMBER = {"1": "source", "2": "normalized", "3": "structural",
                   "4": "lifted", "5": "canonical"}


def _print_describe_detail(key: str, fn, args) -> int:
    """`describe_detail()`'s result, printed as `mathema describe`'s
    single-function view: signature + identity hashes, inferred
    domains (each tagged with its source), claims (statement + LaTeX +
    verified verdict when one exists), the careful lines (known edges
    just outside a declared domain, information only), then the tier
    ladder; one
    section per tier, in ladder order, `--tier` narrowing to just one
    (accepted either by name or by its 1-5 ladder position, translated
    to the real tier name here so `describe_detail()` itself only ever
    deals in names). A tier marked unavailable still prints its own
    real reason, never a silent gap."""
    from .audit import describe_detail

    tier = _TIER_BY_NUMBER.get(args.tier, args.tier)
    detail = describe_detail(key, fn, root=args.root, depth=args.depth, tier=tier)
    print(f"{key}{detail['signature']}")
    print(f"  sig_hash:  {detail['identity']['sig_hash']}")
    print(f"  form_hash: {detail['identity']['form_hash']}")
    print()
    print("Domains:")
    if detail["domains"]:
        from .grammar import render_domain_bound
        for d in detail["domains"]:
            print(f"  {d['param']}: {render_domain_bound(d['domain'])}  ({d['source']})")
    else:
        print("  (none inferred)")
    print()
    print("Claims:")
    if detail["claims"]:
        for c in detail["claims"]:
            verdict = f"  [{c['verdict']}]" if c["verdict"] else ""
            print(f"  {c['name']}: {c['statement']}{verdict}")
            print(f"    latex: {c['latex']}")
    else:
        print("  (none declared)")
    print()
    if detail.get("careful"):
        for line in detail["careful"]:
            print(line)
        print()
    if detail.get("concepts"):
        print("Concepts: " + ", ".join(detail["concepts"]))
    if detail.get("references"):
        print("Links:")
        for r in detail["references"]:
            where = f"  {r['url']}" if r.get("url") else ""
            print(f"  [{r['via']}] {r['title']}{where}")
    if detail.get("concepts") or detail.get("references"):
        print()
    for t, r in detail["tiers"].items():
        note = "" if r["available"] else "  (not available)"
        print(f"--- {t}{note} ---")
        print(r["text"])
        print()
    return 0


def cmd_docsync(args) -> int:
    """`mathema docsync`: the sync pass over the layered store,
    materialize every authoring surface into
    the declared layer (.mathema/declared/), surface claim conflicts
    (the docstring's version offered over the declared file's), report
    docstring Claims:-block drift, and regenerate the index. The only
    docstring EDIT is the explicit --write-docstrings opt-in, which
    appends verified-but-unlisted claim names to an existing Claims:
    block; nothing ever creates a block or rewrites human prose."""
    from .sync import sync

    report = sync(args.target, root=args.root,
                  write_docstrings=args.write_docstrings)
    print(f"materialized {len(report.materialized)} declared entr"
          f"{'y' if len(report.materialized) == 1 else 'ies'} under "
          f".mathema/declared/")
    for c in report.conflicts:
        if c.get("kind") == "supersession":
            # the verified layer is the record: an authored change to
            # a verified claim is a deliberate supersession, gated by
            # its own acceptance, never auto-resolved here
            print(f"SUPERSESSION {c['key']}: claim {c['claim']!r} was "
                  f"re-authored on the {c['surface']} but is already "
                  f"verified")
            print(f"  verified: {c['verified']}")
            print(f"  authored: {c['authored']}")
            print("  the verified version is the one checked; to adopt "
                  "the authored version run:")
            print(f"    mathema accept {c['key']} {c['claim']} "
                  f"--as superseded")
            continue
        print(f"CONFLICT {c['key']}: claim {c['claim']!r} differs between "
              f"the docstring and the declared file (not yet verified)")
        print(f"  [d]ocstring: {c['docstring']}")
        print(f"  [f]ile:      {c['declared']}")
        choice = "d" if args.yes else input(
            "  keep which version? [d/f/s(kip)] ").strip().lower()
        if choice == "d":
            _accept_docstring_claim(args.root, c)
            print("  declared file updated to the docstring version")
        elif choice == "f":
            print(f"  keeping the declared file's version, update the "
                  f"docstring line for {c['claim']!r} to match (or rerun "
                  f"with --write-docstrings after removing it)")
        else:
            print("  left as is; verify will keep flagging this conflict")
    for d in report.drift:
        names = ", ".join(d["names"])
        if d["kind"] == "unknown-in-docstring":
            print(f"drift {d['key']}: docstring Claims: names not in "
                  f"declared or verified: {names}")
        else:
            print(f"drift {d['key']}: claims not listed in the docstring "
                  f"Claims: block: {names}"
                  + ("" if args.write_docstrings else
                     "  (add with --write-docstrings)"))
    for k in report.docstrings_written:
        print(f"wrote missing claim names into {k}'s Claims: block")
    for r in report.stale_records:
        # :draft
        print(f"note {r['key']}: the stored text of claim {r['claim']!r} "
              f"could not be read; the next verify checks the claim again "
              f"and replaces it")
    for d in report.defects:
        print(f"FAIL {d['message']}")
    for a in report.ambiguous:
        from .verify import ambiguous_text_note
        print(ambiguous_text_note(a["key"], a, command="docsync"))
    for u in report.unreadable:
        from .conjecture import _diagnostic
        which = f"claim {u['claim']!r}" if u["claim"] else "a claim"
        # :draft
        print(f"UNREADABLE {u['where']} {u['key']}: {which} does not read "
              f"({u['error']}); this function was not synced")
        print()
        # :draft
        print(_diagnostic(
            "a claim does not read", u["claim"], u["key"],
            f"in {u['where'] or 'its docstring or claims file'}",
            f"The claim does not read ({u['error']}), so this function was "
            f"not synced; correct the claim there and run mathema docsync "
            f"again.", u.get("location")))
    if report.index_path:
        print(f"index -> {report.index_path}")
    if report.index_error:
        index = os.path.normpath(os.path.join(args.root, ".mathema", "index.yaml"))
        # :draft
        print(f"Error: the index was not written\n\n"
              f"  on {index}\n\n"
              f"index not written: {report.index_error}. Every function "
              f"named was synced; make {index} writable and "
              f"run mathema docsync again to write the index.",
              file=sys.stderr)
    if args.report or args.write:
        import types
        for t in args.target:
            shim = types.SimpleNamespace(target=t, root=args.root,
                                         write=args.write)
            _docsync_checklist(shim)
    if report.unreadable:
        return 2
    if report.defects:
        return 1
    return 1 if ((report.conflicts and not args.yes)
                 or report.index_error) else 0


def _accept_docstring_claim(root: str, conflict: dict) -> None:
    """Intent:
        The conflict resolution write: replace the declared file's
        statement for one claim with the docstring's version, in
        whichever claims file declares it (deepest wins, matching
        load_declared's own precedence).
    """
    import yaml

    from .spec import _is_claim_file, _SKIP_DIRS
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for name in filenames:
            path = os.path.join(dirpath, name)
            if _is_claim_file(dirpath, name):
                candidates.append(path)
    for path in sorted(candidates,
                       key=lambda p: p.count(os.sep), reverse=True):
        doc = yaml.safe_load(open(path)) or {}
        entry = doc.get(conflict["key"])
        if not entry:
            continue
        for c in entry.get("claims") or []:
            if c.get("name") == conflict["claim"]:
                # the docstring claim's STRUCTURED shape replaces the
                # file's, statement and domain both, never a
                # rendered display string
                raw = conflict["docstring_raw"]
                c["statement"] = raw.get("statement") or raw.get("law")
                c.pop("law", None)
                if raw.get("domain"):
                    c["domain"] = raw["domain"]
                else:
                    c.pop("domain", None)
                if raw.get("route") and raw["route"] != "best":
                    # only an EXPLICIT [derive]/[probe] tag transfers;
                    # an untagged docstring line (default best) keeps
                    # the declared file's route; the conflict is
                    # about the statement, never a silent evidence
                    # downgrade
                    c["route"] = raw["route"]
                from .sync import yaml_has_comments
                with open(path, encoding="utf-8") as fh:
                    commented = yaml_has_comments(fh.read())
                if commented:
                    print(f"  WARN {os.path.relpath(path, root)} has YAML "
                          f"comments, which do not survive this rewrite; "
                          f"keep a claim's annotation in its `note:` "
                          f"field, which persists through every rewrite")
                with open(path, "w") as fh:
                    yaml.safe_dump(doc, fh, sort_keys=False,
                                   allow_unicode=True)
                from ._run_scope import wrote
                wrote(path)
                return


def cmd_describe(args) -> int:
    """`mathema describe <target>`: with a single target that resolves
    to exactly one function (a full dotted key, or a `target:name`
    shorthand, see `targets.resolve`), print that one function's full
    detail view (`_print_describe_detail`). Otherwise, the original
    behavior: list every function key `audit.discover()` finds under
    the given targets, each with its own rendered signature,
    deliberately lighter than `mathema audit`: no declared-claims
    lookup, no coverage report, no docstring scoring, no derivability
    computation, just discovery plus a signature."""
    import os

    from .audit import describe_rows

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)

    if args.issue:
        # the structured failure report (the old `mathema issue` verb):
        # build reason_codes.build_issue_record()'s payload for exactly
        # one function, print it, and offer the write under
        # .mathema/issues/. Not-written is a normal outcome (the
        # function is derivable, or the user declined), exit 0
        from .reason_codes import issue as _issue
        if len(args.target) != 1:
            raise TargetError("describe --issue takes exactly one target")
        _key, fn = resolve_function(args.target[0], args.root)
        _issue(fn, include_source=args.include_source,
               include_falsified=args.include_falsified, root=args.root)
        return 0

    targets = list(args.target)
    if len(targets) == 1:
        t = resolve(targets[0], args.root)
        if len(t.functions) == 1:
            key, fn = next(iter(t.functions.items()))
            return _print_describe_detail(key, fn, args)
        if t.module_name is not None:
            # a file-path spelling resolves to a dotted module; the
            # list mode below enumerates by dotted name
            targets = [t.module_name]

    rows = describe_rows(targets)
    if not rows:
        print(f"mathema describe: no functions found under {', '.join(args.target)}")
        return 0
    for r in rows:
        print(f"{r['key']}{r['signature']}")
    print(f"\n{len(rows)} function{'s' if len(rows) != 1 else ''} found")
    return 0


def _docsync_checklist(args) -> int:
    """`mathema docsync <target> [--write]`: the docstring side of the
    sync loop, per function. A function with a docstring gets its
    sync checklist (`docstring.docstring_sync`); one without gets a
    proposed docstring generated from its declared/verified claims and
    intent (`docstring.generate_docstring`), printed only, unless
    `--write` is passed, in which case each proposal is offered with a
    y/N prompt before `write_docstring()` inserts it. Creation only,
    never a rewrite of existing prose; exit code is always 0; this
    command measures and offers, it doesn't gate."""
    import os

    from .docstring import (docstring_sync, docstring_sync_checklist,
                            generate_docstring, write_docstring)

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    for key, fn in sorted(resolve(args.target, args.root).functions.items()):
        name = key.rsplit(".", 1)[-1]
        from .analysis import docstring_of
        if docstring_of(fn).strip():
            sync = docstring_sync(fn, root=args.root)
            print(f"{name}: docstring present, docsync {sync.percent}%")
            for line in docstring_sync_checklist(sync):
                print(f"  {line}")
            continue
        proposal = generate_docstring(fn, key=key, root=args.root)
        if proposal is None:
            print(f"{name}: no docstring, and no declared/verified intent or "
                  "claims to generate one from")
            continue
        print(f"{name}: no docstring, proposed:")
        for line in proposal.splitlines():
            print(f"    {line}")
        if args.write:
            answer = input(f"write this docstring into {name}'s source file? [y/N] ")
            if answer.strip().lower() == "y":
                path = write_docstring(fn, proposal)
                print(f"  written to {path}")
            else:
                print("  skipped")
    return 0



def _exclusive_group(claim_name: str) -> str | None:
    from .families import EXCLUSIVE_GROUPS
    base = claim_name.split("[", 1)[0]
    for group, members in EXCLUSIVE_GROUPS.items():
        if base in members:
            return group
    return None


def _suggested_policies(fn, declared_rows: list) -> list:
    """The policy rows mathema writes for a function that its declared
    claims do not state: each parameter's default, derived or observed
    behaviour at a value that is not there, and each raise no claim
    accounts for, decided on the declared claims' own calls."""
    import mathema

    from .spec import entry_claims
    from .verify import split_unparseable_entry
    readable, _ = split_unparseable_entry({"claims": declared_rows})
    claims = entry_claims(readable) if declared_rows else []
    rec = mathema.check(fn, claims=claims)
    return [p for p in rec.probes
            if (p.meta or {}).get("mathema.policy")
            and (p.meta or {}).get("mathema.surface") == "mathema"]


def _policy_state(p) -> str:
    """`confirmed` (holds or proven, written by --write), `contradicted`
    (a row with a word the code does not follow), or `unaccounted` (a
    raise or a mixed case with no word to write)."""
    if p.verdict in ("holds", "proven"):
        return "confirmed"
    if (p.meta or {}).get("mathema.policy", {}).get("sentence"):
        return "unaccounted"
    return "contradicted"


def _policy_line(p) -> str:
    """One policy row as the record prints it, indented for a listing."""
    pol = p.meta["mathema.policy"]
    mark = {"holds": "holds    ", "proven": "proven   ",
            "falsified": "falsified"}.get(p.verdict, p.verdict)
    if pol.get("sentence"):
        line = f"    {mark} {p.name}: {pol['sentence']}"
    else:
        line = f"    {mark} {p.name}: {p.statement}   [{pol.get('reason')}]"
    for extra in (pol.get("said"), pol.get("next")):
        if extra and p.verdict not in ("holds", "proven"):
            line += "\n             " + str(extra).replace("\n", "\n             ")
    return line


def _policy_note(p) -> str:
    """The note a written policy row carries: that mathema wrote it and
    where the word came from, and, when the code contradicts it, the
    contradiction and the date; never the evidence of one run."""
    import datetime
    pol = p.meta["mathema.policy"]
    reason = pol.get("reason") or ""
    source = reason.split("; ", 1)[0].split(". ", 1)[0]
    if source.startswith("default"):
        source = "mathema's " + source
    elif source.startswith("from ") and ", which f calls" not in source \
            and "policy row" in source:
        source += ", which f calls"
    note = f"written by mathema claims --write: {source}"
    if p.verdict == "falsified":
        contradiction = reason.split(" instead: ", 1)
        did = contradiction[0].rsplit("f ", 1)[-1] if len(contradiction) == 2 else ""
        what = contradiction[1] if len(contradiction) == 2 else ""
        note += (f"; contradicted by the code on {datetime.date.today().isoformat()}: "
                 f"f {did}, {what}")
    return note


def _contradiction_words(p) -> str:
    """`f drops, nan in, 1.0 out` from a contradicted row's reason."""
    reason = p.meta["mathema.policy"].get("reason") or ""
    parts = reason.split(" instead: ", 1)
    if len(parts) != 2:
        return reason
    return f"f {parts[0].rsplit('f ', 1)[-1]}, {parts[1]}"


def _write_policies(args, declared_rows: list, policies: list) -> int:
    """Write every policy row mathema writes for a function into the
    declared claims file, each under the name the record prints and with
    a note saying where it came from, the contradicted ones too with the
    contradiction; a raise or a case no claim accounts for has no word
    to write, and the write line says what to state instead."""
    import yaml

    from ._missing_words import options, remedy_statements
    path = os.path.join(args.root or ".", "claims", "policies.claims.yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc: dict = {}
    if os.path.exists(path):
        with open(path) as fh:
            doc = yaml.safe_load(fh) or {}
    have = {c.get("statement") for c in declared_rows}
    rows = doc.setdefault(args.key, {}).setdefault("claims", [])
    have |= {c.get("statement") for c in rows}
    names = {c.get("name") for c in declared_rows} | {c.get("name") for c in rows}
    written: list = []
    contradicted: list = []
    for p in policies:
        if _policy_state(p) == "unaccounted" or p.statement in have or p.name in names:
            continue
        rows.append({"name": p.name, "statement": p.statement, "note": _policy_note(p)})
        written.append(p.name)
        if _policy_state(p) == "contradicted":
            contradicted.append(p)
    if not rows:
        doc.pop(args.key, None)
    rel = os.path.relpath(path, args.root or ".")
    if written:
        with open(path, "w") as fh:
            yaml.safe_dump(doc, fh, sort_keys=False, allow_unicode=True)
        from ._run_scope import wrote
        wrote(path)
    line = (f"{args.key}: wrote {len(written)} policy row"
            f"{'' if len(written) == 1 else 's'} to {rel}"
            + (f": {', '.join(written)}" if written else ""))
    for p in contradicted:
        corrected = _corrected_text(p)
        line += (f".\nThe code contradicts {p.name} ({_contradiction_words(p)}):\n"
                 + options(["change the word in the file or change f",
                            f"to accept it as a discovery, run: mathema accept "
                            f"{args.key} {p.name} --as discovery"
                            + (f" --corrected \"{corrected}\"" if corrected else "")]))
    for p in policies:
        if _policy_state(p) != "unaccounted":
            continue
        pol = p.meta["mathema.policy"]
        sentence = pol.get("sentence") or ""
        stated = remedy_statements(pol.get("next") or "")
        if sentence.startswith("f has no single policy"):
            line += (f".\nNot written: {p.name}, {sentence}:\n"
                     + options(["change f", f"to see the {len(stated)} rows to state, "
                                f"run: mathema claims {args.key}"]))
        elif "does not declare it" in sentence:
            line += (f".\nNot written: {p.name}, f returns None from present inputs and "
                     f"its return type does not declare it:\n"
                     + options(["make f return a value", "declare: -> Optional[...]"]))
        else:
            line += (f".\nNot written: {p.name}, {_unwritten_words(sentence)}"
                     + (":\n" + options([_alternative(pol),
                                         f"state yourself: {stated[0]}"])
                        if stated else ""))
    print(line)
    return 0


def _corrected_text(p) -> "str | None":
    """The corrected row a contradicted row's own remedy names."""
    found = re.search(r'--corrected "([^"]+)"', p.meta["mathema.policy"].get("next") or "")
    return found.group(1) if found else None


def _unwritten_words(sentence: str) -> str:
    """`f raises TypeError at x = None and no claim says it may` from the
    sentence row `f raised TypeError at x = None, and no claim says it
    may`."""
    text = sentence.replace("f raised ", "f raises ", 1)
    return text.replace(", and no claim says it may", " and no claim says it may")


def _alternative(pol: dict) -> str:
    """What else the author can do about a row with no word to write."""
    if pol.get("kind") == "absent" and pol.get("parameter"):
        return "handle None in f"
    return "change f"


def _list_policies(key: str, policies: list) -> None:
    """The policy rows of one function, grouped by state."""
    params = list(dict.fromkeys(
        (p.meta["mathema.policy"].get("parameter") or "the result") for p in policies))
    n = len(policies)
    print(f"{key}: {n} policy row{'' if n == 1 else 's'} about {', '.join(params)}")
    groups = (("confirmed", f"confirmed by the code (to write these, run: mathema "
                            f"claims {key} --write):"),
              ("contradicted", "contradicted by the code (change the word, the code, "
                               "or accept it as a discovery; --write writes these "
                               "with the contradiction in the note):"),
              ("unaccounted", "not covered by any claim yet (the line beneath says what "
                              "to write, or what to change; --write leaves these out):"))
    for state, title in groups:
        rows = [p for p in policies if _policy_state(p) == state]
        if rows:
            print(f"  {title}")
            for p in rows:
                print(_policy_line(p))


def _write_split(args) -> int:
    """Write a split into the declared claims file: the claim narrowed
    by `--at` (`assuming len(r) >= k`) under the claim's own name, in
    place of a declared row of that name, and the region row
    `is_defined` stating the same lengths on f."""
    import yaml

    from .conjecture import InvalidConjecture, claim as _claim
    from .spec import atomic_write_text
    at = (args.at or "").strip()
    if not re.fullmatch(r"len\(\s*[A-Za-z_]\w*\s*\)\s*>=\s*\d+", at):
        print("mathema claims --split: --at must be a length premise, "
              "`len(r) >= k`")
        return 2
    try:
        name = _claim(args.split).name
        narrowed = f"assuming {at}, {args.split}"
        _claim(narrowed)
    except InvalidConjecture as e:
        print(f"mathema claims --split: {e}")
        return 2
    root = args.root or "."
    path = os.path.join(root, "claims", "adopted.claims.yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc: dict = {}
    if os.path.exists(path):
        with open(path) as fh:
            doc = yaml.safe_load(fh) or {}
    rows = doc.setdefault(args.key, {}).setdefault("claims", [])
    rows[:] = [c for c in rows if c.get("name") not in (name, "is_defined")]
    rows += [{"name": name, "statement": narrowed},
             {"name": "is_defined", "statement": at}]
    atomic_write_text(path, yaml.safe_dump(doc, sort_keys=False,
                                           allow_unicode=True))
    print(f"{args.key}: wrote {name} ({narrowed}) and is_defined ({at}) "
          f"to {os.path.relpath(path, root)}")
    return 0


def cmd_claims(args) -> int:
    """The claim-authoring surface for one function: bare lists what
    the declared layer already states; `--suggest` renders mathema's
    standard-claim suggestions (is_pole_safe, determinism, symmetry,
    ...) with their laws, explicitly, for the user to choose from;
    `--adopt NAME` writes one chosen suggestion into the declared
    claims file, where it becomes an ordinary gated claim. Suggestions
    never live in any layer; they are inferred fresh from the
    function each time; adoption writes the chosen one."""
    import yaml

    from .spec import load_declared
    from .suggest import suggest_claims as _suggest

    if getattr(args, "split", None):
        return _write_split(args)
    _key, fn = resolve_function(args.key, args.root)
    declared = load_declared(args.root)
    entry = (declared.get(args.key) or {}).get("entry") or {}
    declared_rows = entry.get("claims") or []
    declared_names = {c.get("name") for c in declared_rows if c.get("name")}

    if not args.suggest and not args.adopt:
        policies = _suggested_policies(fn, declared_rows)
        if getattr(args, "write", False):
            return _write_policies(args, declared_rows, policies)
        if not declared_rows:
            print(f"{args.key}: no declared claims "
                  f"(to list candidates, run: mathema claims {args.key} --suggest)")
        else:
            print(f"{args.key}: {len(declared_rows)} declared claim(s)")
            for c in declared_rows:
                print(f"  - {c.get('name')}: {c.get('statement') or c.get('law')}"
                      + (f"  [route {c['route']}]" if c.get("route") else ""))
        if policies:
            _list_policies(args.key, policies)
        return 0

    from .suggest import gate_suggestions
    suggestions = _suggest(fn, key=args.key, root=args.root) + gate_suggestions(fn)
    if args.suggest and getattr(args, "format", "text") == "json":
        from .records import claim_statement
        from .families import aspect_label
        from .suggest import bound_annotation_hint, suggestion_sections
        sections = suggestion_sections(fn, suggestions)
        rows = [[cj.name, claim_statement(cj).strip(),
                 cj.route, cj.name in declared_names,
                 aspect_label(cj.name), section, reason]
                for cj, (section, reason) in zip(suggestions, sections)]
        payload = {"key": args.key,
                   "cols": ["name", "statement", "route", "declared",
                            "aspect", "section", "reason"],
                   "rows": rows}
        hint = bound_annotation_hint(fn)
        if hint:
            payload["hints"] = [hint]
        _emit_json(payload, getattr(args, "output", None))
        return 0
    if args.suggest:
        from .families import aspect_label
        from .records import claim_statement
        from .suggest import suggestion_sections
        print(f"{args.key}: {len(suggestions)} suggested claim(s) "
              "(adopt with: mathema claims KEY --adopt NAME)")
        from ._examine import effects_line
        effects = effects_line(fn)
        if effects is not None:
            # what the function does beyond returning a value, always
            # stated beside its suggestions
            print(f"  effects: {effects['line']}")
        sections = suggestion_sections(fn, suggestions)

        def line(cj) -> str:
            marker = " [already declared]" if cj.name in declared_names else ""
            return (f"  - {cj.name}: {claim_statement(cj)}"
                    f"  [route {cj.route}]{marker}")
        alone = [(cj, why) for cj, (sec, why) in zip(suggestions, sections)
                 if sec == "individual"]
        asked = [cj for cj, (sec, _r) in zip(suggestions, sections)
                 if sec == "question"]
        doubtful = [(cj, why) for cj, (sec, why) in zip(suggestions, sections)
                    if sec == "unknowable"]
        if alone:
            print(" individual claims:")
            for cj, why in alone:
                print(line(cj))
                if why:
                    print(f"      {why}")
        if asked:
            print(" questions with candidate answers (adopt every answer "
                  "that holds):")
            questions: dict = {}
            for cj in asked:
                questions.setdefault(aspect_label(cj.name), []).append(cj)
            for question, members in questions.items():
                print(f"  {question}:")
                for cj in members:
                    print("  " + line(cj))
        if doubtful:
            print(" likely to be unknowable (adopted only when named):")
            for cj, why in doubtful:
                print(line(cj))
                print(f"      {why}")
        from .suggest import bound_annotation_hint
        hint = bound_annotation_hint(fn)
        if hint:
            print(f"  hint: {hint}")
        return 0

    chosen = next((cj for cj in suggestions if cj.name == args.adopt), None)
    if chosen is None:
        names = ", ".join(cj.name for cj in suggestions) or "none"
        print(f"no suggestion named {args.adopt!r} for {args.key} "
              f"(available: {names})")
        return 2
    if chosen.name in declared_names:
        print(f"{chosen.name} is already declared for {args.key}")
        return 2
    group = _exclusive_group(chosen.name)
    if group:
        clash = [n for n in declared_names
                 if _exclusive_group(n) == group]
        if clash:
            print(f"cannot adopt {chosen.name}: mutually exclusive with the "
                  f"declared {', '.join(sorted(clash))} ({group} group, "
                  "at most one member states the policy)")
            return 2
    from .records import claim_statement
    from .spec import declare
    stanza = declare(chosen)
    stanza.pop("source", None)
    path = os.path.join(args.root, "claims", "adopted.claims.yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc: dict = {}
    if os.path.exists(path):
        with open(path) as fh:
            doc = yaml.safe_load(fh) or {}
    doc.setdefault(args.key, {}).setdefault("claims", []).append(stanza)
    from .spec import atomic_write_text
    atomic_write_text(path, yaml.safe_dump(doc, sort_keys=False,
                                           allow_unicode=True))
    print(f"adopted {chosen.name} into {path}: "
          f"{claim_statement(chosen)}")
    return 0



def _accept_json(args, *, kind: str, plan: "dict | None" = None,
                 applied: bool = False, written: "str | None" = None,
                 error: "str | None" = None, extra: "dict | None" = None,
                 code: int = 1) -> int:
    """Intent:
        One JSON envelope for every acceptance path. `plan_acceptance`
        hands back the whole live YAML document under "doc" (and a
        "claim" aliasing into it), so this serializes an explicit
        allowlist, never the plan wholesale.
    """
    if error is not None:
        _emit_json({"ok": False, "error": error, "kind": kind,
                    "key": args.key, "applied": False},
                   getattr(args, "output", None))
        return code
    plan = plan or {}
    body = {"ok": True, "kind": kind, "key": args.key,
            "claim": plan.get("claim_name", getattr(args, "claim", None)),
            "as": plan.get("as") or getattr(args, "as_", None),
            "by": plan.get("by"), "verdict": plan.get("verdict"),
            "applied": applied, "written": written,
            "actions": list(plan.get("actions") or [])}
    for key in ("accepted", "new_verdict", "corrected_statement",
                "corrected_name", "corrected_verdict", "corrected_n"):
        if plan.get(key) is not None:
            body[key] = plan[key]
    body.update(extra or {})
    _emit_json(body, getattr(args, "output", None))
    return 0


def _editor_command(path: str, line: int) -> "list | None":
    """Intent:
        The command that opens `path` at `line` in the editor named by
        $EDITOR, as an argument list; None when no editor is set.
    """
    import os
    import shlex
    editor = os.environ.get("EDITOR", "").strip()
    if not editor:
        return None
    return shlex.split(editor) + [f"+{line}", path]


def _intent_item_lines(item: dict, root: str, position: str) -> list:
    """Intent:
        What accepting one pending intent writes, as printed lines: its
        level, key and status, the text, where it is written, and for a
        function the signature and raised exceptions it binds to; a
        stale item also says what changed since it was accepted.
    """
    status = item["status"]
    if status == "stale":
        changed = ", ".join(item.get("changed") or []) or (
            item.get("reason") or "the record")
        since = (f" since {item['accepted_at']}"
                 if item.get("accepted_at") else "")
        status = f"stale: {changed} changed{since}"
    lines = [f"{position} {item['level']} {item['key']} ({status})",
             f"  intent: {item['text']}"]
    if item["level"] == "function":
        lines.append(f"  signature: {item.get('signature')}")
        raises = ", ".join(item.get("raises") or []) or "none"
        lines.append(f"  raises: {raises}")
        if "raised exceptions" in (item.get("changed") or []):
            was = ", ".join(item.get("accepted_raises") or []) or "none"
            lines.append(f"  raises when accepted: {was}")
    if item.get("file"):
        lines.append(f"  source: {_shown_path(item['file'], root)}:"
                     f"{item.get('line') or 1}")
    return lines


def _shown_path(path: str, root: str) -> str:
    """Intent:
        `path` relative to the project root when it lies inside it,
        else as given.
    """
    import os
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    return path if rel.startswith("..") else rel


def _accept_intent_item(root: str, item: dict, by: "str | None",
                        note: "str | None") -> str:
    """Intent:
        Write one pending intent's acceptance, through the same plan
        and apply pair as `mathema accept KEY --intent` (so the human
        check runs for each one). Returns the written line.
    """
    from .acceptance import (apply_intent_acceptance,
                             apply_scope_intent_acceptance,
                             plan_intent_acceptance,
                             plan_scope_intent_acceptance)
    if item["level"] == "function":
        return apply_intent_acceptance(
            plan_intent_acceptance(root, item["key"], by=by, note=note))
    return apply_scope_intent_acceptance(
        plan_scope_intent_acceptance(root, item["key"], by=by, note=note))


def _accept_every_intent(args, by: "str | None") -> int:
    """Intent:
        `mathema accept --intent` with no key: every stated intent
        that waits on a person, top down, each shown and answered
        [y]es / [n]o / [e]dit / [q]uit; with `--yes`, the whole list
        printed and then each item accepted. JSON mode lists the
        pending intents and writes nothing.
    """
    import subprocess

    from .acceptance import pending_intents, reread_intent
    root = args.root
    items = pending_intents(root)
    if getattr(args, "format", "text") == "json":
        return _accept_json(
            args, kind="intents", applied=False,
            plan={"actions": [f"accept the stated intent of {i['key']} "
                              f"as documented" for i in items]},
            extra={"intents": [
                {**i, "file": (_shown_path(i["file"], root)
                               if i.get("file") else None)}
                for i in items]})
    if not items:
        print("no intents to accept: every stated intent is accepted "
              "and current")
        return 0
    total = len(items)
    print(f"{total} intent{'s' if total != 1 else ''} to accept"
          + (f", by {by}" if by else ""))
    print("  a function's acceptance binds to its signature, raised "
          "exceptions and text;\n  a package, module or codebase "
          "acceptance binds to its text")
    if args.yes:
        for n, item in enumerate(items, 1):
            print("\n".join(_intent_item_lines(item, root, f"[{n}/{total}]")))
        for item in items:
            print(f"written: {_accept_intent_item(root, item, by, args.note)}")
        return 0
    accepted = skipped = 0
    for n, item in enumerate(items, 1):
        current: "dict | None" = item
        while current is not None:
            print("\n".join(_intent_item_lines(current, root,
                                               f"[{n}/{total}]")))
            try:
                answer = input("accept? [y]es / [n]o / [e]dit / [q]uit "
                               ).strip().lower()
            except EOFError:
                answer = "q"
            if not sys.stdin.isatty():
                # answers read from a pipe are echoed, so the transcript
                # reads as the terminal session would
                print(answer)
            if answer in ("y", "yes"):
                print(f"written: "
                      f"{_accept_intent_item(root, current, by, args.note)}")
                accepted += 1
                break
            if answer in ("n", "no"):
                skipped += 1
                break
            if answer in ("q", "quit"):
                print(f"{accepted} accepted, {skipped} skipped, "
                      f"{total - accepted - skipped} not reached")
                return 0
            if answer not in ("e", "edit"):
                continue
            path, line = current.get("file"), current.get("line") or 1
            if not path:
                print("  no source file to open for this intent")
                continue
            command = _editor_command(path, line)
            if command is None:
                print(f"  no $EDITOR set; the intent is at "
                      f"{_shown_path(path, root)}:{line}; edit it there, "
                      f"then answer e to read it again")
            else:
                subprocess.call(command)
            fresh = reread_intent(root, current)
            if fresh is None:
                print("  no intent to accept there now")
                skipped += 1
                break
            if fresh.get("live_text"):
                print(f"  the docstring now reads: {fresh['live_text']}")
                print(f"  the record still holds the earlier text; run "
                      f"`mathema verify {fresh['key']}`, then accept it")
                skipped += 1
                break
            current = fresh
    print(f"{accepted} accepted, {skipped} skipped")
    return 0


def _accept_context(args, by: str | None) -> int:
    """Intent:
        The context acceptances: --intent (declared -> documented, the
        human rung) and --concepts/--dismiss-concepts (tag curation).
        Same prompted contract as claim acceptance.
    """
    from .acceptance import (AcceptanceError, UnknownAcceptanceTarget,
                             apply_intent_acceptance,
                             apply_scope_intent_acceptance,
                             plan_intent_acceptance,
                             plan_scope_intent_acceptance)

    as_json = getattr(args, "format", "text") == "json"
    if args.intent and not args.key:
        if args.concepts or args.dismiss_concepts:
            print("cannot accept: --concepts and --dismiss-concepts "
                  "name one function; give its key")
            return 2
        return _accept_every_intent(args, by)
    if args.intent:
        import importlib
        is_scope = args.key == "__project__"
        if not is_scope:
            try:
                importlib.import_module(args.key)
                is_scope = True     # resolves as a module: scope level
            except Exception:
                is_scope = False
        kind = "scope-intent" if is_scope else "intent"
        planner = (plan_scope_intent_acceptance if is_scope
                   else plan_intent_acceptance)
        applier = (apply_scope_intent_acceptance if is_scope
                   else apply_intent_acceptance)
        try:
            plan = planner(args.root, args.key, by=by, note=args.note)
        except AcceptanceError as e:
            code = 2 if isinstance(e, UnknownAcceptanceTarget) else 1
            if as_json:
                return _accept_json(args, kind=kind, error=str(e), code=code)
            print(f"cannot accept: {e}")
            return code
        if as_json:
            if not args.yes:
                return _accept_json(args, kind=kind, plan=plan,
                                    applied=False)
            return _accept_json(args, kind=kind, plan=plan, applied=True,
                                written=applier(plan))
        print(f"accept the stated intent of {args.key} as documented"
              + (f", by {by}" if by else ""))
        print("  it binds to the text alone (scope level)" if is_scope
              else "  it binds to the signature, the raised exceptions and "
                   "the text; a body-only refactor keeps it, an interface "
                   "or wording change re-opens it")
        if not args.yes and not _confirmed(1):
            print("nothing written")
            return 1
        applier(plan)
        print("written.")
        if is_scope:
            return 0
    if args.concepts or args.dismiss_concepts:
        from .concepts import accept_concepts
        accepted = [c.strip() for c in (args.concepts or "").split(",")
                    if c.strip()]
        dismissed = [c.strip() for c in
                     (args.dismiss_concepts or "").split(",") if c.strip()]
        if as_json and not args.yes:
            # concepts curation writes immediately; JSON mode still
            # previews rather than acting without an explicit yes
            return _accept_json(
                args, kind="concepts", applied=False,
                extra={"concepts_accepted": accepted,
                       "concepts_dismissed": dismissed},
                plan={"actions": [
                    f"accept concepts {accepted}" if accepted else "",
                    f"dismiss concepts {dismissed}" if dismissed else ""]})
        summary = accept_concepts(args.root, args.key, accepted,
                                  dismissed, by=by)
        if as_json:
            return _accept_json(
                args, kind="concepts", applied=True, written=summary,
                extra={"concepts_accepted": accepted,
                       "concepts_dismissed": dismissed})
        print(f"written: {summary}")
    return 0


def _record_lock_stamp(root: str, key: str, entry_lock: "dict | None",
                       event: "dict | None" = None) -> None:
    """Reflect a lock change onto the verified record when one exists:
    set or drop the `locked` stamp, append the event to the record's
    lock history, restamp integrity, write back. Missing record: fine,
    the next sweep stamps it from the meta file."""
    import yaml

    from .spec import (find_record, integrity_checksum, verified_dir,
                       write_yaml)
    path = find_record(verified_dir(root), key)
    if path is None:
        return
    doc = yaml.safe_load(open(path)) or {}
    entry = doc.get(key)
    if not entry:
        return
    if entry_lock is None:
        entry.pop("locked", None)
    else:
        entry["locked"] = {k: entry_lock[k]
                           for k in ("form", "at", "by") if k in entry_lock}
    if event:
        entry.setdefault("lock_history", []).append(event)
    entry.setdefault("identity", {})["integrity"] = integrity_checksum(entry)
    write_yaml(path, doc,
               header=f"machine record; binds to form "
                      f"{(entry.get('identity') or {}).get('form')}")


def cmd_lock(args) -> int:
    """`mathema lock KEY`: pin the function's form hash so `mathema
    verify` fails (and refuses to re-adjudicate) if the body changes.
    Docstring edits stay allowed; the form hash never saw them. The
    safe direction, so no prompt and agents may run it; the way back
    is `mathema unlock`, which is a human act."""
    import os

    from . import analyze
    from .acceptance import default_identity
    from .locks import lock
    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    key, fn = resolve_function(args.key, args.root)
    facts = analyze(fn)
    entry = lock(args.root, key, facts.form,
                 by=default_identity(), note=args.note)
    _record_lock_stamp(args.root, key, entry)
    print(f"locked {key} at form {entry['form']}")
    print("the body can no longer change under a CDD loop; docstring "
          "edits are unaffected. A human unlocks with: "
          f"mathema unlock {key}")
    return 0


def cmd_unlock(args) -> int:
    """`mathema unlock KEY`: the human act that releases a lock.
    Deliberately has no --yes, and prompts for the PIN when one is
    configured: an agent freezes, a person thaws."""
    import datetime

    from . import auth
    from .acceptance import default_identity
    from .locks import load_locks, unlock
    entry = load_locks(args.root).get(args.key)
    if entry is None:
        print(f"{args.key} is not locked")
        return 2
    print(f"{args.key} is locked at form {entry.get('form')}"
          + (f", by {entry['by']}" if entry.get("by") else "")
          + (f", since {entry['at']}" if entry.get("at") else ""))
    if entry.get("note"):
        print(f"  note: {entry['note']}")
    answer = input("unlock it? [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        print("still locked")
        return 1
    attestation = auth.require_human(f"unlock {args.key}")
    unlock(args.root, args.key)
    event = {"at": datetime.date.today().isoformat(), "event": "unlocked"}
    by = default_identity()
    if by:
        event["by"] = by
    if attestation:
        event["verified_by"] = dict(attestation)
    _record_lock_stamp(args.root, args.key, None, event)
    print(f"unlocked {args.key}")
    return 0


def cmd_pin(args) -> int:
    """`mathema pin`: manage the human-verification credential that
    gates acceptance (and unlock). `set` stores a memorised PIN;
    `rotate` replaces it after verifying the current one; `remove`
    deletes it (verifying first); `status` reports method and key id,
    never the secret. All interactive: the credential exists precisely
    so that a non-interactive caller cannot supply it."""
    from . import auth

    current = auth.configured()
    if args.action == "status":
        if current is None:
            print("no PIN configured; acceptance and unlock run "
                  "without human verification")
            return 0
        print(f"method {current['method']}, key {current['key']}, "
              f"set {current.get('created', 'unknown')}")
        print(f"credential file: {auth.config_path()}")
        return 0
    if args.action == "set" and current is not None:
        print(f"a credential is already set (key {current['key']}); "
              f"use `mathema pin rotate` to replace it")
        return 2
    if args.action in ("rotate", "remove"):
        if current is None:
            print("no PIN configured")
            return 2
        # replacing or removing the gate is itself gated, or an agent
        # could reset the PIN to one it knows
        auth.require_human(f"pin {args.action}")
    if args.action == "remove":
        auth.remove()
        print("credential removed; acceptance and unlock now run "
              "without human verification")
        return 0
    # set / rotate
    pin = auth.prompt_new_pin()
    info = auth.set_pin(pin)
    print(f"PIN set (key {info['key']}). Acceptance and unlock now "
          f"prompt for it.")
    return 0


def _accept_rename(args, by: "str | None", as_json: bool) -> int:
    """Intent:
        `mathema accept NEW --as reconciled --from OLD`: the human
        rename of a moved function's record. Prints the plan, asks
        once, and asks again when the record's form hash differs from
        the live function's (`--accept-form-change` answers that one
        ahead of time). JSON mode previews without `--yes`, like every
        acceptance.
    """
    from .acceptance import (AcceptanceError, UnknownAcceptanceTarget,
                             apply_acceptance, describe_acceptance,
                             plan_rename)
    if args.as_ != "reconciled":
        _bad_argument("mathema accept: --from only accompanies --as "
                      "reconciled (a record rename)")
    if getattr(args, "all_records", False):
        _bad_argument("mathema accept: --from renames one record and does "
                      "not combine with --all")
    if not args.key or args.claim:
        _bad_argument("mathema accept: --from takes exactly one key, the "
                      "function's new dotted key, and no claim name")
    try:
        plan = plan_rename(args.root, args.key, args.from_key, by=by,
                           note=args.note,
                           confirm_form_change=args.accept_form_change)
    except UnknownAcceptanceTarget as e:
        if as_json:
            return _accept_json(args, kind="rename", error=str(e), code=2)
        _bad_argument(f"mathema accept: {e}")
    except AcceptanceError as e:
        if as_json:
            return _accept_json(args, kind="rename", error=str(e))
        print(f"cannot accept: {e}")
        return 1
    extra = {"from": plan["from"], "form_matches": plan["form_matches"],
             "recorded_form": plan["recorded_form"],
             "live_form": plan["live_form"]}
    if as_json:
        if not args.yes:
            return _accept_json(args, kind="rename", plan=plan,
                                applied=False, extra=extra)
        try:
            summary = apply_acceptance(plan)
        except AcceptanceError as e:
            return _accept_json(args, kind="rename", error=str(e))
        return _accept_json(args, kind="rename", plan=plan, applied=True,
                            written=summary, extra=extra)
    for line in describe_acceptance(plan):
        print(line)
    if not plan["form_matches"] and not args.accept_form_change and args.yes:
        print(f"cannot accept: the form hashes differ "
              f"({plan['recorded_form']} recorded, {plan['live_form']} "
              f"live); --yes does not answer that, pass "
              f"--accept-form-change as well, or run without --yes and "
              f"confirm at the prompt. Nothing written")
        return 1
    if not args.yes:
        if not _confirmed(1):
            print("nothing written")
            return 1
        if not plan["form_matches"] and not args.accept_form_change:
            answer = input("the record was made for different code; rename "
                           "it anyway? [y/N] ").strip().lower()
            if answer not in ("y", "yes"):
                print("nothing written")
                return 1
            plan["confirm_form_change"] = True
    try:
        apply_acceptance(plan)
    except AcceptanceError as e:
        print(f"cannot accept: {e}")
        return 1
    print("written.")
    print(f"next, to check it at its new location, run: mathema verify "
          f"{args.key}")
    return 0


def _accept_transition(args, by, as_json: bool) -> int:
    """`mathema accept KEY CLAIM... --transition`: acknowledge the open
    transitions on the named claims, printing them first and writing
    nothing without a yes (JSON mode: a plan unless --yes)."""
    from .acceptance import (AcceptanceError, UnknownAcceptanceTarget,
                             apply_transition_acknowledgement,
                             plan_transition_acknowledgement)
    if args.as_:
        _bad_argument("mathema accept: --transition takes no --as")
    if not args.key or not args.claims:
        _bad_argument("mathema accept: --transition needs a key and the "
                      "claims whose transitions to acknowledge")
    try:
        plan = plan_transition_acknowledgement(
            args.root, args.key, list(dict.fromkeys(args.claims)),
            by=by, note=args.note)
    except AcceptanceError as e:
        code = 2 if isinstance(e, UnknownAcceptanceTarget) else 1
        if as_json:
            _emit_json({"kind": "transition", "error": str(e)},
                       getattr(args, "output", None))
            return code
        print(f"cannot accept: {e}")
        return code
    if as_json:
        written = apply_transition_acknowledgement(plan) if args.yes else []
        _emit_json({"kind": "transition", "key": plan["key"],
                    "transitions": plan["lines"], "applied": bool(args.yes),
                    "written": written}, getattr(args, "output", None))
        return 0
    print(f"acknowledge on {plan['key']}" + (f", by {by}" if by else "") + ":")
    for line in plan["lines"]:
        print(line)
    if not args.yes and not _confirmed(1):
        print("nothing written")
        return 1
    apply_transition_acknowledgement(plan)
    print("written.")
    return 0


def cmd_accept(args) -> int:
    """The human decision verb: annotate adjudicated claims of one
    function with an acceptance (`--as evidence | risk | discovery`).
    Prompted once, the exact write is printed first and nothing happens
    without a yes.
    Deliberately CLI-only: acceptance is a human act, never exposed to
    agent tooling or any MCP surface."""
    from .acceptance import (AcceptanceError, UnknownAcceptanceTarget,
                             apply_acceptance, apply_acceptances,
                             corrected_stub, default_identity,
                             describe_acceptance, plan_acceptance,
                             plan_acceptances, suggest_acceptance)

    _require_readable_policy("accept", args.root)
    by = args.by or default_identity()
    args.claims = list(getattr(args, "claims", None) or [])
    args.claim = args.claims[0] if args.claims else None
    if args.intent or args.concepts or args.dismiss_concepts:
        return _accept_context(args, by)
    as_json = getattr(args, "format", "text") == "json"
    if getattr(args, "transition", False):
        return _accept_transition(args, by, as_json)
    if getattr(args, "from_key", None):
        return _accept_rename(args, by, as_json)
    if getattr(args, "accept_form_change", False):
        _bad_argument("mathema accept: --accept-form-change only "
                      "accompanies --as reconciled --from OLD_KEY")
    if args.as_ == "reconciled" and getattr(args, "all_records", False):
        # batch reconcile: clear a whole merge/rebase in one human act
        from .acceptance import mismatched_records, reconcile_all
        keys = mismatched_records(args.root)
        if not keys:
            print("nothing to reconcile: every record's checksum matches")
            return 0
        print(f"accept {len(keys)} record{'s' if len(keys) != 1 else ''} "
              f"as reconciled" + (f", by {by}" if by else ""))
        for k in keys:
            print(f"  {k}: its integrity is re-stamped over its current "
                  f"contents and anchored to HEAD")
        if not args.yes and not _confirmed(len(keys)):
            print("nothing written")
            return 1
        reconcile_all(args.root, keys, by=by, note=args.note)
        print("written.")
        return 0
    if not args.key:
        print("cannot accept: a key is required (or, to clear a whole "
              "merge: --as reconciled --all)")
        return 2
    claim_names = list(dict.fromkeys(args.claims or []))
    if len(claim_names) > 1 and as_json:
        return _accept_json(args, kind="claim", code=2,
                            error="JSON mode accepts one claim per run; "
                                  "name one claim")
    if len(claim_names) > 1 and getattr(args, "corrected", None):
        print("cannot accept: --corrected states the correction of one "
              "claim; name one claim with it")
        return 2
    # guide a newcomer who omits --as with a claim: infer the natural kind
    # from the claim's verdict and say why. The confirmation below still
    # makes it a deliberate act; the JSON path stays explicit.
    kinds: dict = {}
    if not args.as_ and claim_names and not as_json:
        for name in claim_names:
            try:
                kind, verdict, reason = suggest_acceptance(args.root,
                                                           args.key, name)
            except AcceptanceError as e:
                print(f"cannot accept: {e}")
                return 2 if isinstance(e, UnknownAcceptanceTarget) else 1
            print(f"no --as given: {name} is {verdict}, so accepting as "
                  f"{kind} ({reason})")
            kinds[name] = kind
        args.as_ = kinds[claim_names[0]]
    if not args.as_ or (not claim_names and args.as_ != "reconciled"):
        msg = ("an acceptance needs --as, and a claim name for every kind "
               "but `--as reconciled` (which re-stamps the whole record); "
               "or use --intent / --concepts")
        if as_json:
            _accept_json(args, kind="claim", error=msg)
            return 2
        print(f"cannot accept: {msg}")
        return 2
    if getattr(args, "corrected", None) and args.as_ != "discovery":
        print("cannot accept: --corrected only accompanies --as discovery")
        return 2
    try:
        if args.as_ == "reconciled":
            plans = [plan_acceptance(args.root, args.key, None, "reconciled",
                                     by=by, note=args.note)]
        else:
            plans = plan_acceptances(
                args.root, args.key,
                [(name, kinds.get(name, args.as_)) for name in claim_names],
                by=by, note=args.note,
                corrected=getattr(args, "corrected", None))
    except AcceptanceError as e:
        code = 2 if isinstance(e, UnknownAcceptanceTarget) else 1
        if as_json:
            return _accept_json(args, kind="claim", error=str(e), code=code)
        print(f"cannot accept: {e}")
        return code
    if as_json:
        # plan-only unless --yes: a client previews the change, shows
        # it to a human, then re-runs with --yes. JSON mode never
        # prompts, so a non-interactive caller can't hang on stdin.
        plan = plans[0]
        if not args.yes:
            return _accept_json(args, kind="claim", plan=plan,
                                applied=False)
        summary = apply_acceptance(plan)
        return _accept_json(args, kind="claim", plan=plan, applied=True,
                            written=summary)
    for plan in plans:
        for line in describe_acceptance(plan):
            print(line)
    if not args.yes and not _confirmed(len(plans)):
        print("nothing written")
        return 1
    apply_acceptances(plans)
    print("written.")
    for plan in plans:
        stub = corrected_stub(plan)
        if stub is not None and not plan.get("declared_edits"):
            print("declared-layer stanza: add this to the claims file that "
                  f"declares {plan['claim_name']}, in its place (the "
                  "retired claim stays in the record's discoveries "
                  "section):")
            print(f"  - name: {stub['name']}")
            print(f"    statement: \"{stub['statement']}\"")
            print(f"    route: {stub['route']}")
    return 0


def _confirmed(count: int) -> bool:
    """Intent:
        Ask the one confirmation an acceptance takes, naming how many
        acceptances it covers when there are several. True on a yes.
    """
    question = ("write this acceptance? [y/N] " if count == 1
                else f"write these {count} acceptances? [y/N] ")
    return input(question).strip().lower() in ("y", "yes")


def _add_gate_flags(parser, *, default_strict: bool) -> None:
    """Intent:
        The one strictness spelling: mutually exclusive
        `--strict`/`--lenient` resolving to `args.strict`, with the
        per-command default stated in the help text. check defaults
        lenient (the authoring loop iterates while claims are still
        being written); verify defaults strict (CI gates a store that
        is supposed to be settled).
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--strict", dest="strict", action="store_true",
                       help="unverifiable (skipped) claims nobody "
                            "accepted as risk fail too; falsified and "
                            "unaccepted-unknown claims fail in every mode"
                            + (" (the default here)" if default_strict
                               else ""))
    group.add_argument("--lenient", dest="strict", action="store_false",
                       help="report unverifiable claims instead of "
                            "failing on them; accepted risk passes in "
                            "both modes"
                            + ("" if default_strict
                               else " (the default here)"))
    parser.set_defaults(strict=default_strict)


def cmd_mcp(args) -> int:
    """`mathema mcp serve`: run the MCP server (stdio transport) over
    mathema's library surface. Needs the optional extra
    (`pip install mathema[mcp]`); without it, a clean install hint and
    exit 2, never a traceback."""
    import os

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from .interfaces.mcp.server import build_server
        server = build_server()
    except ImportError:
        print("mathema: the MCP interface needs the optional extra, "
              "pip install mathema[mcp]", file=sys.stderr)
        return 2
    server.run()
    return 0


def cmd_coverage(args) -> int:
    """`mathema coverage [targets]`: implementation coverage, the share
    of each function's own lines backed by evidence, unioned across a
    test run, a mathema probe/examine trial, and a derive-route proof.
    A SEPARATE pass, never part of the fast `check` loop; the probe
    source needs the optional `coverage` extra (the row says so when it
    is missing). Omit targets to cover every function the store knows
    under `--root`, the rootwide analogue of `verify`."""
    import os

    from .impl_coverage import project_coverage, remedy
    from .inventory import stamp_coverage_sources

    root = os.path.abspath(args.root)
    if getattr(args, "stamp", False):
        written = stamp_coverage_sources(root)
        if written is None:
            print("no coverage.json/.coverage report to stamp")
            return 1
        print(f"stamped {os.path.relpath(written, root)}: the report's "
              "freshness is now judged by each source file's content hash")
        return 0
    if root not in sys.path:
        sys.path.insert(0, root)
    pc = project_coverage(args.target, root=root,
                          run_tests=getattr(args, 'run_tests', False))
    if not pc.functions:
        print("no functions found")
        return 0
    for fc in pc.functions:
        if not fc.statements:
            # no statement line to read: coverage unknown, never full
            print(f"   -  {fc.key}  [no source]")
            continue
        srcs = "+".join(k for k in ("test", "probe", "derive")
                        if k in fc.by_source) or "-"
        line = f"{fc.percent:3d}%  {fc.key}  [{srcs}]"
        r = remedy(fc)
        if r:
            line += f"  -> {r}"
        print(line)
    if not any(fc.statements for fc in pc.functions):
        print("\nimplementation coverage: unknown (no source to read)")
        return 0
    print(f"\nimplementation coverage: {pc.percent}%")
    if pc.potential_percent > pc.percent:
        print(f"(up to {pc.potential_percent}% after re-running the tests)")
    method = pc.functions[0].freshness
    if method == "hash":
        print("test report freshness: by content hash (coverage.sources.json)")
    elif method == "mtime":
        print("test report freshness: by file modification time (to judge "
              "by content, after the tests run: mathema coverage --stamp)")
    return 0


def _badges_progress(stream, every: int = 50):
    """Intent:
        A `repo_badges` progress callback that writes
        `badges: <done>/<total> functions, <elapsed>s` to `stream` after
        every `every` functions and after the last, or None when
        `stream` is not a terminal.
    """
    import time
    if not getattr(stream, "isatty", lambda: False)():
        return None
    started = time.monotonic()

    def _report(done: int, total: int) -> None:
        if done % every and done != total:
            return
        elapsed = time.monotonic() - started
        print(f"badges: {done}/{total} functions, {elapsed:.0f}s",
              file=stream, flush=True)

    return _report


def cmd_badges(args) -> int:
    """`mathema badges [targets]`: the three badges, implementation
    (code), intent (spec), and clarity (behaviour), each 0-100, rolled up
    to the repo with intent and clarity weighted by each function's
    CENTRALITY (a core function counts more than a leaf; implementation
    stays a raw line ratio). Renders them as a radar triangle, with
    the overall health number the area the three span on spokes 120
    degrees apart. Prints the triangle; with `--out [DIR]`
    also writes the artifacts (the ASCII triangle, one shields.io
    JSON per badge, a colored SVG twin, a JSON snapshot for CI to
    diff, and a paste-ready README snippet) to DIR, defaulting to the standard `.mathema/badges/` under
    `--root` so a README can embed `triangle.svg` by its in-repo path.
    Omit targets for the rootwide analogue of verify. Unless
    MATHEMA_BADGES is on, it prints the one line saying where badges
    now come from, writes nothing and returns 0."""
    import os

    from .badges import (MOVED_NOTICE, core_badges_enabled, render_triangle,
                         repo_badges, write_badges)

    if not core_badges_enabled():
        print(MOVED_NOTICE)
        return 0
    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    out_dir = None
    if args.out is not None:
        out_dir = (args.out if os.path.isabs(args.out)
                   else os.path.join(root, args.out))
        # the output directory is made first, so an unwritable one stops
        # the command before anything is printed
        os.makedirs(out_dir, exist_ok=True)
    scores = repo_badges(args.target or None, root=root,
                         progress=_badges_progress(sys.stderr),
                         jobs=args.jobs,
                         cache="refresh" if args.refresh else True)
    for key, steps in scores.capped.items():
        print(f"{key}: stopped at the wall-clock cap "
              f"({', '.join(steps)})", file=sys.stderr)
    print(render_triangle(scores.implementation, scores.intent,
                          scores.clarity))
    if out_dir is not None:
        written, pruned = write_badges(scores, out_dir)
        print(f"\nwrote {len(written)} artifacts to {out_dir}")
        for path in pruned:
            print(f"pruned stale badge artifact: "
                  f"{os.path.relpath(path, out_dir)}")
    return 0


def cmd_compendium(args) -> int:
    """`mathema compendium status [<library>]`: where the project stands
    with each third-party library its functions call (the claims files
    about it, the called functions with no claims, and how many rows of
    the rest are verified locally, trusted, falsified or unsettled),
    writing nothing. `mathema compendium export <library>`: for a
    library author, write the proven and held claims this project's
    verified store holds about <library>'s functions as a compendium
    claims file (`compendium: <library>`, `versions: ">=<installed
    major.minor>"`), by default to `claims/<library>.claims.yaml` under
    the root, for downstream projects to use. Each row carries the
    verdict it reached as its claimed level; a consumer verifies or
    accepts it before resting a claim on it. `mathema compendium
    update [--dry-run]`: pin the non-default literal arguments the
    project's calls pass into rows of its own compendium files, and
    widen a used row's own `versions:` range once verify has recorded
    it holding on the installed version, printing every change."""
    import os

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)
    if args.action == "update":
        from .compendium.update import run_update
        for line in run_update(root, dry_run=args.dry_run):
            print(line)
        return 0
    if args.action == "status":
        from .compendium.status import compendium_status, render_status
        data = compendium_status(root, args.library)
        if args.json:
            import json
            print(json.dumps(data, indent=2))
        else:
            print(render_status(data))
        return 0
    from .compendium.export import write_compendium
    from .spec import load_verified

    if not args.library:
        raise TargetError("compendium export needs the library to export, for "
                          "example: mathema compendium export mylib")
    if not any(k.split(".")[0] == args.library for k in load_verified(root)):
        raise TargetError(f"no verified records for library "
                          f"{args.library!r} under {root}; nothing to export")
    notes: list = []
    path = write_compendium(args.library, root=root, out=args.out,
                            notes=notes)
    for line in notes:
        print(f"note {line}")
    if path is None:
        print(f"nothing written: no verified row of {args.library!r} is "
              f"left to export")
        return 1
    print(f"wrote the {args.library!r} compendium claims file to {path}")
    return 0


def _resolve_root(value: "str | None") -> str:
    """Intent:
        The project root a command works against. An explicit --root
        is an instruction and is taken verbatim. Otherwise the root is
        DISCOVERED: the nearest ancestor holding a `.mathema/` store,
        else the enclosing git repository, else the working directory.
        Running from inside a package used to create a whole second
        store there; a store is the product, so it is found rather
        than scattered.
    Notes:
        The upward search stops at the enclosing repository's top: a
        `.mathema/` above it belongs to something else. The home
        directory's `.mathema/` is per-user configuration, never a
        project store, unless the home directory is itself the
        repository.
    """
    if value is not None:
        return os.path.abspath(value)
    here = os.path.abspath(os.getcwd())
    top = None
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=5)
        found = out.stdout.strip()
        if out.returncode == 0 and found and os.path.isdir(found):
            top = os.path.abspath(found)
    except Exception:
        pass
    boundary = os.path.realpath(top) if top else None
    home = os.path.realpath(os.path.expanduser("~"))
    path = here
    while True:
        real = os.path.realpath(path)
        if real == home and boundary != home:
            break
        if os.path.isdir(os.path.join(path, ".mathema")):
            return path
        if real == boundary:
            break
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return top or here


def main(argv: list[str] | None = None) -> int:
    """The `mathema` CLI entry point: builds the argument parser for
    every subcommand and dispatches to the matching `cmd_*` function,
    returning its exit code (0 clean, 1 gate failure, 2 usage/target/
    authoring error or a claim family that fails to load, 130
    interrupted). `argv=None` reads from
    `sys.argv` (the normal case); passing an explicit list is for
    testing/programmatic invocation."""
    from . import badges as _badges
    ap = _Parser(prog="mathema",
                                 description="Claim-Driven Development: turn "
                                             "software intent into verifiable "
                                             "evidence.")
    from . import __version__
    ap.add_argument("--version", action="version",
                    version=f"mathema {__version__}",
                    help="print the installed mathema version and exit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check", help="interactive: check one file, "
                                      "one function, or one ad-hoc claim")
    pc.add_argument("target",
                    help="what to check: a dotted name (pkg.mod, "
                         "pkg.mod.fn, pkg.mod:fn) or a file path "
                         "(file.py, file.py:fn); files are imported "
                         "with real package context, so relative "
                         "imports inside them work")
    pc.add_argument("--root", default=None,
                    help="project root to import dotted targets "
                         "relative to (default .)")
    pc.add_argument("--claim", action="append", metavar="LAW",
                    help='ad-hoc claim to check, e.g. "f(-x) == -f(x)" '
                         "(repeatable)")
    pc.add_argument("--domain", action="append", metavar="name=lo:hi",
                    help="declared parameter range (repeatable)")
    _add_trials_downscale(pc)
    pc.add_argument("--format", default="text",
                    choices=["text", "json", "junit", "github", "md",
                             "compact"],
                    help="report format: json for artifacts, compact for "
                         "one-line JSON a program reads, junit for GitLab "
                         "test reports, github for Actions annotations, md for "
                         "step summaries")
    pc.add_argument("--output", default=None, metavar="FILE",
                    help="write the report to a file instead of stdout")
    _add_gate_flags(pc, default_strict=False)
    pc.set_defaults(fn=cmd_check)

    pv = sub.add_parser("verify", help="test runner: check again every "
                                       "recorded function whose form hash "
                                       "changed (strict by default)")
    pv.add_argument("target", nargs="*",
                    help="dotted key(s) to re-verify and re-stamp on their "
                         "own (e.g. after a merge), or claims file path(s) "
                         "whose every entry is checked up front (a "
                         "library's compendium file included, "
                         "mathema/compendium/... naming a bundled one); "
                         "omit to sweep the whole project, where library "
                         "claims are checked only for the library "
                         "functions the project calls")
    pv.add_argument("--root", default=None,
                    help="project root holding .mathema/verified and claimspec.yaml")
    # :draft
    pv.add_argument("--all", action="store_true",
                    help="check every function again and rewrite its record, "
                         "even one that is fresh")
    pv.add_argument("--status", nargs="?", const=True, default=None,
                    metavar="TARGET",
                    help="report fresh/stale per @track_claims-tagged "
                         "function and check nothing (always exit "
                         "0); an optional TARGET (dotted name or file "
                         "path) is imported first so its tagged "
                         "functions register")
    _add_trials_downscale(pv)
    pv.add_argument("--format", default="text", choices=["text", "json"],
                    help="report format: json emits the sweep as data "
                         "(per-key rows in the same claim vocabulary "
                         "`check --format compact` and the MCP tools use)")
    pv.add_argument("--output", metavar="FILE",
                    help="write the report to a file instead of stdout")
    pv.add_argument("--verbose", action="store_true",
                    help="list every function, the fresh ones that passed "
                         "too; by default the text report lists only the "
                         "functions checked again or with a problem, then "
                         "the summary")
    _add_gate_flags(pv, default_strict=True)
    pv.set_defaults(fn=cmd_verify)

    pcov = sub.add_parser("coverage", help="implementation coverage: the "
                          "share of each function's lines backed by a test, "
                          "a probe, or a proof")
    pcov.add_argument("target", nargs="*",
                      help="importable module/package name(s); omit to cover "
                           "every function the store knows under --root, the "
                           "rootwide analogue of verify")
    pcov.add_argument("--root", default=None,
                      help="project root holding .mathema/ and any coverage "
                           "report to merge")
    pcov.add_argument("--stamp", action="store_true",
                      help="record the content hash of every source file the "
                           "existing coverage report measured, so its "
                           "freshness is judged by content, not file times; "
                           "run after the tests that produced the report")
    pcov.add_argument("--run-tests", action="store_true",
                      help="first re-run the project's tests under coverage to "
                           "refresh the test source (the reclaim path); needs "
                           "the coverage extra installed")
    pcov.set_defaults(fn=cmd_coverage)

    pb = sub.add_parser("badges", help="the three badges (implementation, "
                        "intent, clarity) as a radar triangle")
    pb.add_argument("target", nargs="*",
                    help="importable module/package name(s); omit for the "
                         "rootwide analogue of verify")
    pb.add_argument("--root", default=None,
                    help="project root holding .mathema/")
    pb.add_argument("--out", nargs="?", default=None,
                    const=_badges.DEFAULT_BADGE_DIR, metavar="DIR",
                    help="also write the artifacts (ASCII triangle, "
                         "shields JSON per badge, SVG, snapshot, README "
                         "snippet); bare --out writes to "
                         f"the standard {_badges.DEFAULT_BADGE_DIR}/ under "
                         "--root, or pass an explicit DIR")
    pb.add_argument("--jobs", type=int, default=_badges.default_jobs(),
                    metavar="N",
                    help="score the functions in N worker processes "
                         f"(default {_badges.default_jobs()}, the CPU "
                         "count up to 4; 1 scores them in this process)")
    pb.add_argument("--refresh", action="store_true",
                    help="compute every function again and rewrite the "
                         "badges cache (a function's cached result is "
                         "otherwise kept while it, everything it "
                         "statically reaches and their records are "
                         "unchanged)")
    pb.set_defaults(fn=cmd_badges)

    pcomp = sub.add_parser("compendium", help="the claims about the "
                           "libraries a project calls: status reports "
                           "where the project stands with each; update "
                           "brings the project's compendium files in "
                           "line with its calls; export publishes a "
                           "library author's own verified claims as a "
                           "compendium claims file")
    pcomp.add_argument("action", choices=["status", "update", "export"],
                       help="status: for each third-party library the "
                            "project's functions call, its claims files, "
                            "the called functions with no claims, and how "
                            "many rows are verified locally, trusted, "
                            "falsified or unsettled (writes nothing); "
                            "update: for each call passing a non-default "
                            "literal argument no row pins, add pinned "
                            "copies of the function's rows to the "
                            "project's compendium file, each only when it "
                            "holds against the installed library, and widen a used row's own "
                            "versions range once verify recorded it "
                            "holding on the installed version; "
                            "export: for a library author, write the "
                            "library's proven and held claims from the "
                            "verified store as a claims file with "
                            "compendium: and versions:, for downstream "
                            "projects to use")
    pcomp.add_argument("library", nargs="?", default=None,
                       help="status: one library to report on (default: "
                            "every third-party library called); export: "
                            "the importable package name to export "
                            "verified claims for (e.g. mylib)")
    pcomp.add_argument("--root", default=None,
                       help="project root holding .mathema/verified")
    pcomp.add_argument("--out", default=None, metavar="PATH",
                       help="export: output file (default "
                            "claims/<library>.claims.yaml under --root)")
    pcomp.add_argument("--json", action="store_true",
                       help="status: the same report as JSON")
    pcomp.add_argument("--dry-run", action="store_true",
                       help="update: print the changes, write nothing")
    pcomp.set_defaults(fn=cmd_compendium)

    pa = sub.add_parser("audit", help="population report: every function "
                                      "found under the given targets, "
                                      "claimed/pure/test-covered or not")
    pa.add_argument("target", nargs="+",
                    help="importable module, package, or module:function "
                         "name(s), e.g. mypkg (whole package, walks every "
                         "submodule), mypkg.submodule (one module), or "
                         "mypkg.submodule:my_fn (one function/method); "
                         "must already be importable, pip install -e it "
                         "first")
    pa.add_argument("--root", default=None,
                    help="project root holding claims/ and any coverage.json/.coverage")
    pa.add_argument("--exclude", action="append", metavar="ANALYSIS",
                    help="skip an analysis entirely (not just hide its column), "
                         "comma-separated or repeatable: derivable, complexity, "
                         "typing, scope, tested, docs, docsync")
    pa.add_argument("--docs", action="store_true",
                    help="skip the wide table entirely and report per-function "
                         "checkbox breakdowns of just the docs criteria (the "
                         "quality checklist and the docsync schema, both); "
                         "nothing else is computed either")
    pa.add_argument("--deriv-report", action="store_true",
                    help="the full per-function detail below the table: "
                         "underivability reasons with the reason-code "
                         "hints, and each function's complete module-state "
                         "view (the names the grid's vars/mutates cells "
                         "condense, with the file lines they appear at)")
    pa.add_argument("--one-line", action="store_true",
                    help="one row per function with the full dotted key "
                         "and no cell compression (the tree layout's "
                         "module/class nesting, name ellipses, and +N "
                         "condensing all off)")
    pa.add_argument("--index", action="store_true",
                    help="write the global index record instead of the "
                         "table: every function key with its source "
                         "file/line, marked verified where a record "
                         "exists (.mathema/index.yaml)")
    pa.add_argument("--compact", action="store_true",
                    help="column-oriented JSON instead of the grid: "
                         "{prefix, cols, rows} with column names once, "
                         "the shared key prefix factored out, and raw "
                         "values (null for missing) (aligns with MCP "
                         "tool)")
    pa.add_argument("--filter", action="append", metavar="TERM",
                    help="keep only matching rows (implies --compact): "
                         "derive_unlock classes (actionable, limitation, "
                         "N/A), claimed/unclaimed, derivable/underivable, "
                         "underclaimed (fewer claims than the function's "
                         "own floor), or col~text / ~text column matches; "
                         "comma-separated or repeatable. Terms in the same "
                         "dimension combine with or (actionable,limitation = "
                         "either), terms in different dimensions with and")
    pa.add_argument("--cols", action="append", metavar="COL",
                    help="columns for --compact (implies it), "
                         "comma-separated or repeatable, e.g. "
                         "key,lines,claims,derivable,blocker,typed,tested; "
                         "blocker_hint/blocker_unlock carry the remedy in "
                         "the row itself, and claims_vs_floor puts the "
                         "claim count beside the floor; the resolved "
                         "selection is echoed back in the output's cols "
                         "field")
    pa.set_defaults(fn=cmd_audit)

    pi = sub.add_parser("init", help="scaffold the git ergonomics for a "
                                     "tracked store (.gitattributes + "
                                     ".mathema/.gitignore), and bare declared "
                                     "claim stubs for any unclaimed target")
    pi.add_argument("target", nargs="*",
                    help="importable module or package name(s), same as "
                         "audit; omit to scaffold only the git files")
    pi.add_argument("--root", default=None, help="project root to write claims/ under")
    pi.add_argument("--agents", nargs="?", const="auto", default=None,
                    metavar="TOOL",
                    choices=["auto", "claude", "codex", "gemini", "cursor",
                             "copilot", "windsurf", "cline",
                             "zed", "aider", "jules", "agents", "roo"],
                    help="also vendor the mathema-agents skills for your agent "
                         "tool (claude, codex, gemini, cursor, copilot, "
                         "windsurf, cline); bare --agents auto-detects the one "
                         "your project already uses")
    pi.add_argument("--agents-url", default=None,
                    help="git URL for the skills repo (default the public "
                         "mathema-agents; also read from MATHEMA_AGENTS_URL)")
    pi.add_argument("--agents-ref", default=None,
                    help="branch or tag of the skills repo to fetch "
                         "(default: the branch matching your mathema minor "
                         "line, e.g. v0.6, falling back to its default "
                         "branch); an explicit ref is never substituted")
    pi.add_argument("--force", action="store_true",
                    help="overwrite vendored agent files that already exist")
    pi.add_argument("--ci", nargs="?", const="github", default=None,
                    metavar="PROVIDER", choices=["github", "gitlab"],
                    help="also scaffold the verify-gate CI fragment for "
                         "PROVIDER (github, gitlab); bare --ci means github. "
                         "Written only where absent, then it is yours to edit")
    pi.set_defaults(fn=cmd_init)

    pr = sub.add_parser("review", help="the claim-level delta of the verified "
                        "store since a git ref (verdict flips, added/removed "
                        "claims, reconciles), the reviewer's view of a PR")
    pr.add_argument("ref", nargs="?", default="HEAD",
                    help="base git ref to compare the working tree against "
                         "(default HEAD)")
    pr.add_argument("--root", default=None, help="project root holding .mathema/")
    pr.add_argument("--format", default="text", choices=["text", "json"],
                    help="text (default) or json for a CI comment")
    pr.add_argument("--output", metavar="FILE",
                    help="write the report to a file instead of stdout")
    pr.set_defaults(fn=cmd_review)

    ps = sub.add_parser("docsync", help="sync the layered store: "
                        "materialize authoring surfaces into the declared "
                        "layer, surface conflicts and docstring drift, "
                        "regenerate the index")
    ps.add_argument("target", nargs="*",
                    help="importable module/package name(s); omit to sync "
                         "every function the store already knows under "
                         "--root, the rootwide analogue of `verify`")
    ps.add_argument("--root", default=None,
                    help="project root holding claims/ and .mathema/")
    ps.add_argument("--write-docstrings", action="store_true",
                    help="append verified-but-unlisted claim names to "
                         "existing Claims: blocks in source docstrings, "
                         "the explicit authoring edit, never implicit")
    ps.add_argument("--yes", action="store_true",
                    help="resolve every conflict as the docstring version "
                         "without prompting")
    ps.add_argument("--report", action="store_true",
                    help="also print the per-function docstring sync "
                         "checklist (the old docsync view)")
    ps.add_argument("--write", action="store_true",
                    help="offer generated docstrings for functions that "
                         "have none (y/N per function; creation only, "
                         "never a rewrite)")
    ps.set_defaults(fn=cmd_docsync)

    pd = sub.add_parser("describe", help="list every function key found "
                                         "under the given targets, with "
                                         "its own signature")
    pd.add_argument("target", nargs="+",
                    help="importable module, package, or module:function "
                         "name(s), same convention as audit")
    pd.add_argument("--root", default=None,
                    help="project root to import targets relative to")
    pd.add_argument("--depth", type=_non_negative_int, default=3,
                    help="callee-inlining depth for the tier-ladder diagram "
                         "(single-function mode only; default 3)")
    pd.add_argument("--tier",
                    choices=("source", "normalized", "structural", "lifted", "canonical",
                            "1", "2", "3", "4", "5"),
                    default=None,
                    help="narrow the tier ladder to just this one tier, by "
                         "name, or by its ladder position 1-5 (1=source, "
                         "2=normalized, 3=structural, 4=lifted, 5=canonical); "
                         "single-function mode only, default shows all five")
    pd.add_argument("--issue", action="store_true",
                    help="build a structured failure report for exactly "
                         "one function and offer to write it under "
                         ".mathema/issues/ (never makes a network "
                         "request)")
    pd.add_argument("--include-source", action="store_true",
                    help="with --issue: include the function's source in "
                         "this one payload (never remembered)")
    pd.add_argument("--include-falsified", action="store_true",
                    help="with --issue: also report an undiagnosed "
                         "falsified claim, not just a skipped one")
    pd.set_defaults(fn=cmd_describe)

    pcl = sub.add_parser("claims", help="claim authoring surface: list a "
                         "function's declared claims, render mathema's "
                         "suggested standard claims, or adopt one into the "
                         "declared layer (suggestions never live in any "
                         "record)")
    pcl.add_argument("key", help="module-qualified function key (funcs.ema)")
    pcl.add_argument("--suggest", action="store_true",
                     help="render the suggested standard claims with laws "
                          "and exclusivity groups")
    pcl.add_argument("--adopt", default=None, metavar="NAME",
                     help="write the named suggestion into the declared "
                          "claims file (claims/adopted.claims.yaml)")
    pcl.add_argument("--write", action="store_true",
                     help="write the suggested policy claims (what each "
                          "parameter does at a value that is not there) into "
                          "claims/policies.claims.yaml")
    pcl.add_argument("--split", default=None, metavar="CLAIM",
                     help="write CLAIM narrowed to the lengths where it "
                          "holds (with --at) and the region row is_defined "
                          "for those lengths into the declared claims file "
                          "(claims/adopted.claims.yaml)")
    pcl.add_argument("--at", default=None, metavar="PREMISE",
                     help="the length premise a --split narrows to, "
                          "`len(r) >= k`")
    pcl.add_argument("--root", default=None, help="project root")
    pcl.add_argument("--format", default="text", choices=["text", "json"],
                     help="report format: json emits --suggest's rows "
                          "columnar, matching the MCP suggest_claims tool")
    pcl.add_argument("--output", metavar="FILE",
                     help="write the report to a file instead of stdout")
    pcl.set_defaults(fn=cmd_claims)

    pac = sub.add_parser("accept", help="human decision layer: accept one "
                         "checked claim's evidence, own its risk, or "
                         "diagnose its falsification as a discovery (prompted; "
                         "prints the exact write first)")
    pac.add_argument("key", nargs="?", default=None,
                     help="function key (the record under .mathema/verified/), "
                          "module, package or __project__; omit only with "
                          "`--as reconciled --all`, or with --intent to "
                          "walk every intent waiting to be accepted")
    pac.add_argument("claims", nargs="*", default=[], metavar="CLAIM",
                     help="claim names inside that record, accepted "
                          "together under one prompt (omit for "
                          "--intent / --concepts / --as reconciled)")
    pac.add_argument("--all", dest="all_records", action="store_true",
                     help="with `--as reconciled`: reconcile every record "
                          "whose checksum no longer matches, in one act "
                          "(the whole post-merge state at once)")
    pac.add_argument("--intent", action="store_true",
                     help="accept the function's stated intent as "
                          "documented, the human rung; binds to the "
                          "signature, the raised-exception surface, and "
                          "the intent text (a body-only refactor keeps "
                          "it, any of those changing re-opens it). A "
                          "module, package or __project__ key binds to "
                          "the text. With no key: every stated intent "
                          "not yet accepted, or accepted and since "
                          "changed, top down, each answered y/n/e/q "
                          "(--yes prints the list, then accepts each; "
                          "--format json lists them and writes nothing)")
    pac.add_argument("--transition", action="store_true",
                     help="acknowledge the open verdict transitions on the "
                          "named claims (a claim that weakened, regressed, "
                          "strengthened or was fixed since an earlier run); "
                          "the gate stops acting on them, and the record "
                          "keeps who acknowledged each and when")
    pac.add_argument("--concepts", default=None, metavar="A,B",
                     help="accept concepts (tags) as documented, "
                          "comma-separated, lightweight, never gates")
    pac.add_argument("--dismiss-concepts", default=None, metavar="C,D",
                     help="dismiss suggested concepts so they never "
                          "re-suggest (recorded in "
                          ".mathema/meta/concepts.yaml)")
    pac.add_argument("--corrected", default=None, metavar="LAW",
                     help="with --as discovery: the corrected claim to "
                          "declare in place of the falsified one, "
                          "checked against the live function before "
                          "anything is written (a correction that itself "
                          "falsifies is refused); without it a sound, "
                          "holding mechanical inverse may be offered")
    pac.add_argument("--as", dest="as_", required=False, default=None,
                     choices=("evidence", "risk", "discovery", "historical",
                              "superseded", "trusted", "reconciled"),
                     help="reconciled: re-stamp a whole record's integrity "
                          "over its current contents after a merge/rebase or "
                          "a declared-claim edit (no claim name); "
                          "evidence: enough empirical support (holds); "
                          "risk: owning an unknown/skipped gap; discovery: "
                          "a falsification that was right about the code and "
                          "wrong about the claim, declares the corrected "
                          "claim. There is no accepting a bug: fix the code "
                          "and the recorded counterexample replays until the "
                          "claim proves.; historical: the code moved past this claim (signature change), keep it as history; trusted: accept a compendium row at its claimed level (testimony; `mathema verify` re-adjudicates it locally)")
    pac.add_argument("--from", dest="from_key", default=None,
                     metavar="OLD_KEY",
                     help="with `--as reconciled`: rename OLD_KEY's record "
                          "to KEY, for a function that moved (carries its "
                          "claims, acceptance history, lineage and "
                          "sign-offs; the old record is removed)")
    pac.add_argument("--accept-form-change", action="store_true",
                     help="with `--from`: rename even though the record's "
                          "form hash differs from the live function's")
    pac.add_argument("--by", default=None,
                     help="who decided (default: git config user.name)")
    pac.add_argument("--note", default=None, help="free-text rationale")
    pac.add_argument("--yes", action="store_true",
                     help="skip the confirmation prompt (for scripted use "
                          "by a human; never wire this into agent tooling)")
    pac.add_argument("--root", default=None, help="project root")
    pac.add_argument("--format", default="text", choices=["text", "json"],
                     help="report format: json emits the acceptance plan "
                          "and writes nothing unless --yes is also given "
                          "(so a client can preview, then commit); JSON "
                          "mode never prompts")
    pac.add_argument("--output", metavar="FILE",
                     help="write the report to a file instead of stdout")
    pac.set_defaults(fn=cmd_accept)

    ppin = sub.add_parser("pin", help="manage the human-verification "
                          "credential that gates acceptance and unlock "
                          "(a PIN a person knows and an agent does not)")
    ppin.add_argument("action", choices=["set", "rotate", "remove", "status"],
                      help="set a credential, rotate it (verifies the "
                           "current one first), remove it (also verifies), "
                           "or show method and key id")
    ppin.set_defaults(fn=cmd_pin)

    plk = sub.add_parser("lock", help="pin a function's form hash: verify "
                         "fails if the body changes, until a human unlocks "
                         "(docstring edits stay allowed)")
    plk.add_argument("key", help="module-qualified function key, or "
                                 "module:function")
    plk.add_argument("--note", default=None,
                     help="why it is locked, kept with the lock")
    plk.add_argument("--root", default=None,
                     help="project root holding .mathema/")
    plk.set_defaults(fn=cmd_lock)

    pul = sub.add_parser("unlock", help="release a lock (a human act: "
                         "prompted, PIN-verified when one is set, "
                         "deliberately no --yes)")
    pul.add_argument("key", help="the locked function's key")
    pul.add_argument("--root", default=None,
                     help="project root holding .mathema/")
    pul.set_defaults(fn=cmd_unlock)

    pm = sub.add_parser("mcp", help="the MCP interface: serve mathema's "
                        "library surface as MCP tools (needs "
                        "`pip install mathema[mcp]`)")
    pm.add_argument("action", choices=["serve"],
                    help="serve: run the server on stdio")
    pm.add_argument("--root", default=None,
                    help="project root the tools resolve targets and "
                         "stores against")
    pm.set_defaults(fn=cmd_mcp)

    args = ap.parse_args(argv)
    # init may create its root, and `verify --status` always exits 0
    if (getattr(args, "root", None) is not None and args.cmd != "init"
            and getattr(args, "status", None) is None
            and not os.path.isdir(args.root)):
        _bad_argument(f"mathema: --root {args.root!r} is not a directory")
    if getattr(args, "root", None) is None and hasattr(args, "root"):
        args.root = _resolve_root(None)
        if os.path.abspath(args.root) != os.path.abspath(os.getcwd()):
            print(f"mathema: using project root {args.root}")
    import yaml

    from .audit import DiscoveryError
    from .auth import HumanVerificationError
    from .conjecture import InvalidConjecture
    from .locks import LockError
    from .families import _FamilyLoadError
    from .spec import ClaimsFileError
    try:
        return args.fn(args)
    except (DiscoveryError, TargetError, InvalidConjecture, LockError,
            ClaimsFileError, _FamilyLoadError) as e:
        print(f"mathema: {e}", file=sys.stderr)
        return 2
    except HumanVerificationError as e:
        print(f"mathema: {e}", file=sys.stderr)
        return 1
    except yaml.YAMLError as e:
        print(f"mathema: malformed YAML: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"mathema: {e}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
