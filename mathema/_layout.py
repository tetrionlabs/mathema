# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim and the lines under it, as a record prints them.

A claim with lines under it prints as a block. Its first line is the
claim's name, its statement and its overall verdict: falsified, with the
witness, when any line is falsified, otherwise the verdict of its
mathematics. One line follows per aspect of what is known about it:

- `mathematics`: the claim over the numbers of its domain, as derive
  decided it; a verdict reached by running the code is a computation
  line instead;
- `computation`: the claim run in the number representation (`[float]`);
- `policy`: what f does at each value that is not a number, as the call
  `f(nan)`, `f(None)` or `f([])`.

Each line starts with its verdict word (proven, holds, falsified,
unknown); a claim mathema could not run reads unknown, with the reason. A falsified absence or missing line is followed by
its possible fixes.
"""
from __future__ import annotations

import re

#: what a `[float]` companion's family is called
_COMPUTATION = "is_numerically_stable"
_EMPTY = "is_empty_safe"

#: how strong each verdict a line can carry is, weakest first
_STRENGTH = {"skipped": 0, "unknown": 1, "holds": 2, "proven": 3}

_ADMISSIONS = re.compile(r"(?:\|(?:absent|missing|None|null|nan|NA|NaT|unset))+")
_WRITTEN = re.compile(r" \| \{(?:missing|absent|None|null|nan|NA|NaT|unset|∅)"
                      r"(?:, (?:missing|absent|None|null|nan|NA|NaT|unset|∅))*\}")
#: the clause a note gives a pass within the tolerance, with its gap
_WITHIN = re.compile(r"within the (?:default tolerance|tolerance \(|round-off)")
_REALS = {" : float": " ⊂ ℝ", " : int": " ⊂ ℤ", " : complex": " ⊂ ℂ"}


def over_numbers(statement: str) -> str:
    """A claim's statement over the numbers of its domain: every hole or
    absence its bindings admit left out."""
    return _ADMISSIONS.sub("", _WRITTEN.sub("", statement or ""))


def over_the_reals(statement: str) -> str:
    """`over_numbers`, with each number type written as its set."""
    text = over_numbers(statement)
    for typed, spelled in _REALS.items():
        text = re.sub(re.escape(typed) + r"\b", spelled, text)
    return text


def _ran(route) -> bool:
    """Whether a verdict was reached by running the code (a probe route)
    rather than decided by derive."""
    return str(route or "").startswith("probe")


def _aspect(p) -> str:
    """Intent:
        The line a claim's own verdict is shown on: `computation` when
        it was reached by running the code, except a derive disproof
        the code reproduced, which indicts the mathematics (stratum
        `mathematics unsound`, corroboration `reproduced`) and stays on
        the `mathematics` line whichever route reproduced it.
    """
    stratum = getattr(p, "stratum", None) or {}
    if _verdict(p) == "falsified" and stratum.get("mathematics") == "unsound" \
            and (p.meta or {}).get("mathema.corroboration") == "reproduced":
        return "mathematics"
    return "computation" if _ran(p.route) else "mathematics"


def _shown(statement: str, aspect: str) -> str:
    """The claim as the line of `aspect` restates it."""
    return over_the_reals(statement) if aspect == "mathematics" \
        else over_numbers(statement)


def _verdict(p) -> str:
    return (p.verdict or "").split(":", 1)[0]


def _admits(main, param: str, kind: str) -> bool:
    """Intent:
        Whether the claim `main` admits `kind` (`absent` or `missing`)
        at `param`. A parameter reads the admission its record states.
        A path (`o.note`, `o.lines[0]`) reads the claim's own binding of
        that path as a path bound (`PATH_DEFAULTS`, which admits neither
        kind unless the bound says so); a path the claim leaves unbound
        under a root it binds is drawn as the root's language draws it,
        so it admits what the draws reached.
    """
    if "." not in param and "[" not in param:
        admitted = (((main.meta or {}).get("mathema.missing") or {})
                    .get("admitted") or {}).get(param) or {}
        return bool(admitted.get(kind))
    domain = getattr(main, "domain", None) or {}
    if param in domain:
        from .domain import PATH_DEFAULTS, admitted as admits, complete, domain_bound_from_json
        absent, holes = admits(complete(domain_bound_from_json(domain[param]), PATH_DEFAULTS))
        return bool(absent if kind == "absent" else holes)
    root = re.match(r"[A-Za-z_]\w*", param)
    return root is not None and root.group(0) in domain


def _hole_word(main, param: str) -> str:
    """The hole a member-less missing row is about: the parameter's one
    admitted member (`nan` for a float), else the class, `missing`."""
    admitted = (((main.meta or {}).get("mathema.missing") or {})
                .get("admitted") or {}).get(param) or {}
    members = admitted.get("missing")
    if isinstance(members, (list, tuple)) and len(members) == 1:
        return str(members[0])
    return "missing"


def _call(params: list, kinds: dict, param: str, word: str) -> str:
    """`f(nan)`, `f(xs=[..., nan, ...])`: the call a policy line names."""
    from .runtime_types import SEQUENCE_KINDS
    value = word
    if kinds.get(param) in SEQUENCE_KINDS and word not in ("None", "[]"):
        value = f"[..., {word}, ...]"
    return f"f({value})" if len(params) == 1 else f"f({param}={value})"


def _did(counterexample: str) -> str:
    """`returns 1.0` from `x = nan: f returned 1.0`; a witness written as
    calls (`f(None) raises TypeError; f(1.0) returns 1.0`) as it is."""
    if (counterexample or "").startswith("f("):
        return counterexample
    from ._called_text import split_witness
    point, said = split_witness(counterexample or "")
    said = said if said else point
    said = re.sub(r"^f raised ", "raises ", said)
    return re.sub(r"^f returned ", "returns ", said)


#: what a call-form witness says f did after the call
_DID = re.compile(r" (?:raises|returns) ")


def _first_call(witness: str) -> str:
    """The call a witness written as calls opens with: `f(None)` from
    `f(None) raises TypeError; f(1.0) returns 1.0`, `f(d) with d.note
    unset` from `f(d) with d.note unset raises KeyError`."""
    return _DID.split(witness.splitlines()[0], 1)[0]


def _reached(witness: str, kind: str) -> str:
    """What a path witness reached: `d.note unset`, `d.note = null
    (absent)` for an absence and `(hole)` for a hole at a null; from an
    older witness, the text before its colon."""
    if not witness.startswith("f("):
        from ._called_text import split_witness
        return split_witness(witness)[0]
    call = _first_call(witness)
    if " with " not in call:
        return ""
    reached = call.split(" with ", 1)[1]
    if reached.endswith(" = null"):
        reached += " (absent)" if kind == "absent" else " (hole)"
    return reached


def _calls_first(counterexample: str, said: str) -> str:
    """A witness written as calls on the line, `said` on the next; an
    older witness after `said` on one line, as `said; raises TypeError`."""
    if (counterexample or "").startswith("f("):
        return f"{counterexample}\n{said}"
    return f"{said}; {_did(counterexample)}"


def _policy_detail(p) -> str:
    pol = (p.meta or {}).get("mathema.policy") or {}
    if pol.get("sentence"):
        if pol.get("source") != "stated" and p.counterexample \
                and not pol["sentence"].startswith("f has no single policy"):
            return _calls_first(p.counterexample, f"no {pol.get('kind')} policy stated")
        return pol["sentence"]
    behaviour = pol.get("behaviour") or ""
    if pol.get("exception"):
        behaviour += f"({pol['exception']})"
    if pol.get("source") == "default":
        if _verdict(p) in ("holds", "proven"):
            return f"no {pol.get('kind')} policy stated; assumed {behaviour}"
        return _calls_first(p.counterexample, f"no {pol.get('kind')} policy stated")
    source = (pol.get("reason") or "").split("; ", 1)[0]
    if _verdict(p) == "falsified" and (p.counterexample or "").startswith("f("):
        # the calls alone: the fixes under the line say what the word was
        return p.counterexample
    if _verdict(p) == "falsified" and p.counterexample:
        # what f did, beside the word it broke
        said = f"{_did(p.counterexample)}, where the word is {behaviour}"
        return f"{said} ({source})" if source else said
    return f"{behaviour}, {source}" if source else behaviour


#: the policy a row's next step says to state, as the record words it
_CORRECTED = re.compile(r'--corrected "([^"]+)"')


def _intended(stated: str, word: str) -> str:
    """What f does, as the condition of the command that states it: `the
    raise`, `dropping nan`, `giving nan back`, else `that`."""
    if " raises" in stated:
        return "the raise"
    if stated.endswith(" drops"):
        return f"dropping {word}"
    if stated.endswith(" propagates"):
        return f"giving {word} back"
    return "that"


def _fixes(p, key: str, word: str, path: str = "") -> str:
    """The possible fixes under a falsified absence or missing line: the
    command that records what f does as a stated policy, when the row
    names one policy to state, then excluding the value (at `path`, for
    a row about a path into a parameter), then handling it at entry."""
    pol = (p.meta or {}).get("mathema.policy") or {}
    # a row with no single policy needs one claim per case, not one command
    mixed = (pol.get("sentence") or "").startswith("f has no single policy")
    from ._missing_words import remedy_statements
    corrected = _CORRECTED.findall(pol.get("next") or "")
    stated_all = set(corrected) or set(remedy_statements(pol.get("next") or ""))
    # a row whose next step states one claim per member or case has no
    # single command that settles it
    found = None if mixed or len(stated_all) != 1 else stated_all.pop()
    fixes = []
    if found:
        # the condition first, the command last, after a colon
        fixes.append(f"if {_intended(found, word)} is intended, run: mathema accept "
                     f"{key} {p.name} --as discovery --corrected \"{found}\"")
    fixes += [f"exclude {word}" + (f" at {path}" if path else ""),
              f"handle {word} at entry"]
    # each fix on its own line, the command last on its line
    from ._missing_words import options
    return "possible fixes:\n" + "\n".join(f"  {line}" for line in
                                             options(fixes).splitlines())


def _is_return_row(p) -> bool:
    """Whether a policy row is about what f gives back (`absent(f)
    introduces`), rather than about a parameter."""
    pol = (p.meta or {}).get("mathema.policy") or {}
    return pol.get("kind") == "absent" and pol.get("parameter") is None


def _return_fixes(pol: dict) -> str:
    """The possible fixes under a falsified return row: its own next
    step, each option on its own line."""
    nxt = pol.get("next") or ""
    if not nxt:
        return ""
    return "possible fixes:\n" + "\n".join(f"  {line}" for line in nxt.splitlines())


def _conditioning_lines(p, key: str, whole: bool = False) -> list:
    """What the conditioning says under a falsified computation line, and
    the fixes it offers: a `let |inf| be B` a run showed holding, a
    narrower domain where float64 can honour the claim, or accepting the
    discovery. `whole` is whether the claim the line is the computation
    of is proven, so it can be accepted whole."""
    from .conjecture import INFINITY_OFFER
    found = (p.meta or {}).get("mathema.conditioning")
    offer = ((p.meta or {}).get(INFINITY_OFFER) or {}).get("words")
    if not found and not offer:
        return []
    from ._conditioning import fixes as conditioning_fixes
    from ._missing_words import options
    from .gates import computation_line_of
    fixes = conditioning_fixes(found, str(p.name), key,
                               computation_line_of(p.meta), whole=whole,
                               offer=offer)
    words = (found or {}).get("words") or (
        "no conditioning was read at its witness, so whether the loss is "
        "inherent is not decided")
    return [" " * 28 + words,
            " " * 28 + "possible fixes:",
            *(" " * 30 + line for line in options(fixes).splitlines())]


def _split_lines(p, key: str) -> list:
    """The split a claim falsified only below some length is offered as:
    what the witnesses share, and the command that writes the claim
    narrowed to the longer inputs and the region f has a value on."""
    from ._split import split_command
    offer = (p.meta or {}).get("mathema.split")
    if not offer:
        return []
    param, at = offer["param"], offer["at"]
    written = (p.meta or {}).get("mathema.split_statement") or p.statement
    return [" " * 28 + f"every witness has len({param}) < {at}; the claim "
                       f"holds for len({param}) >= {at}, where f is defined",
            " " * 28 + "possible fixes: (i) to split at the shared cause, "
                       "run: " + split_command(key, written, offer)]


def _row(verdict: str, aspect: str, what: str, detail: str = "") -> str:
    verdict = "unknown" if verdict == "skipped" else verdict
    line = f"    {verdict:<9}  {aspect:<11}  {what}"
    detail = detail.replace("\n", "\n" + " " * 28)
    return f"{line}   {detail}" if detail else line


def blocks(probes: list, params: list, kinds: dict, key: str,
           count_words) -> dict:
    """Intent:
        `{id(main probe): [lines]}` for every claim with lines under it,
        and under the key `"used"` the ids of the probes those blocks
        print. A policy row is printed under every claim whose bindings
        admit its kind at its parameter; a stated policy row is a claim
        of its own and stays where it is.
    """
    companions: dict = {}
    for p in probes:
        parent = (p.meta or {}).get("mathema.companion_of")
        if parent:
            companions.setdefault(parent, []).append(p)
    policy = [p for p in probes
              if (p.meta or {}).get("mathema.policy")
              and ((p.meta or {}).get("mathema.policy") or {}).get("source") != "stated"]
    out: dict = {}
    used: set = set()
    by_name = {p.name: p for p in probes}
    for main in probes:
        meta = main.meta or {}
        if meta.get("mathema.companion_of") or meta.get("mathema.policy") \
                or meta.get("mathema.gate"):
            continue
        under = companions.get(main.name, [])
        # a misspecified claim ran nothing, so no default row is about it
        rows = [] if "misspecified" in str(main.verdict) else [
            r for r in policy
            if _is_return_row(r)
            or _admits(main, (r.meta["mathema.policy"].get("parameter") or ""),
                       r.meta["mathema.policy"].get("kind") or "")]
        # the rows of the claim's group that are falsified and printed
        # elsewhere (a stated policy row is a claim of its own)
        group = [by_name[e["row"]] for e in meta.get("mathema.claim_group") or ()
                 if isinstance(e, dict) and e.get("verdict") == "falsified"
                 and e.get("row") in by_name and by_name[e["row"]] not in rows]
        if not under and not rows and not group:
            continue
        lines = []
        falsified = []
        folded = _folded(main, under)
        if meta.get("mathema.empty_input") and folded:
            # the claim was falsified by its empty-input line, and its
            # finding over non-empty inputs, a stand-in's draws, is
            # carried by its `[float]` row
            pass
        elif meta.get("mathema.empty_input"):
            # the claim was falsified by its empty-input line; the
            # mathematics over non-empty inputs is printed as it was found
            found = meta.get("mathema.mathematics") or {}
            verdict = (found.get("verdict") or "unknown").split(":", 1)[0]
            detail = ""
            if verdict == "holds" and found.get("n"):
                detail = count_words(found["n"], meta.get("mathema.drawn"))
            elif verdict in ("unknown", "skipped") and found.get("note"):
                detail = found["note"]
            # a verdict reached by running the code is the computation's
            aspect = "computation" if _ran(found.get("route")) else "mathematics"
            lines.append(_row(verdict, aspect, _shown(main.statement, aspect), detail))
        elif folded:
            # the stand-in's draws are carried by its `[float]` row, the
            # claim's one computation line
            if _verdict(main) == "falsified":
                falsified.append(main.counterexample)
                lines += _split_lines(main, key)
                lines += _conditioning_lines(main, key)
        else:
            aspect = _aspect(main)
            lines.append(_row(_verdict(main), aspect, _shown(main.statement, aspect),
                              _detail(main, count_words)))
            if _verdict(main) == "falsified":
                falsified.append(main.counterexample)
                lines += _split_lines(main, key)
                lines += _conditioning_lines(main, key)
        lines += _extras(main)
        for c in under:
            fam = (c.meta or {}).get("mathema.family")
            if fam == _EMPTY:
                param = c.name.split("[", 1)[-1].rstrip("]")
                what = _call(params, {param: "sequence"} | kinds, param, "[]")
                lines.append(_row(_verdict(c), "policy", what,
                                  c.note if _verdict(c) != "holds" else ""))
                if _verdict(c) == "falsified" and \
                        (c.meta or {}).get("mathema.empty_fixes"):
                    lines += [" " * 28 + part
                              for part in c.meta["mathema.empty_fixes"].splitlines()]
            else:
                shown = over_numbers(c.statement)
                if (c.condition or "").startswith("let |inf| be ") and "|inf|" not in shown:
                    # the pseudo-infinity that bounded the computation
                    shown = f"{c.condition.split(', ', 1)[0]}, {shown}"
                detail = (_folded_detail(main, c, count_words)
                          if folded else _detail(c, count_words))
                lines.append(_row(_verdict(c), "computation", shown, detail))
                lines += _extras(c)
                if _verdict(c) == "falsified":
                    lines += _conditioning_lines(
                        c, key, whole=_verdict(main) == "proven")
            if _verdict(c) == "falsified":
                falsified.append(c.counterexample)
            used.add(id(c))
        for r in rows:
            pol = r.meta["mathema.policy"]
            if _is_return_row(r):
                # what f gives back: the row's own statement, its reason
                # beside it, and its next step as the possible fixes
                lines.append(_row(_verdict(r), "policy", r.statement,
                                  pol.get("sentence") or pol.get("reason") or ""))
                if _verdict(r) == "falsified":
                    falsified.append(r.counterexample)
                    lines += [" " * 28 + part
                              for part in _return_fixes(pol).splitlines()]
                used.add(id(r))
                continue
            param, kind = pol.get("parameter") or "", pol.get("kind") or ""
            word = "None" if kind == "absent" else (
                pol.get("member") or _hole_word(main, param))
            path = param if ("." in param or "[" in param) else ""
            if path:
                # a path is reached through the parameter it starts at,
                # and its witness names the member reached (`o.note =
                # null (absent)`, `order.note unset`)
                root = re.match(r"[A-Za-z_]\w*", path)
                reached = _reached(r.counterexample or "", kind) or f"{path} = {word}"
                word = "unset" if reached.endswith(" unset") else (
                    "null" if kind == "absent" else word)
                what = f"f({root.group(0) if root else path}) at {reached}"
            else:
                what = _call(params, kinds, param, word)
            if pol.get("premise"):
                # a row about one case of the parameter names its case
                what += f" assuming {pol['premise']}"
            lines.append(_row(_verdict(r), "policy", what, _policy_detail(r)))
            if _verdict(r) == "falsified":
                falsified.append(r.counterexample)
                lines += [" " * 28 + part for part in _fixes(r, key, word, path).splitlines()]
            used.add(id(r))
        falsified += [r.counterexample for r in group]
        if falsified and (falsified[0] or "").startswith("f("):
            # a witness written as calls is named by its first call
            head = f"falsified at {_first_call(falsified[0])}"
        elif falsified and _LINK.match(falsified[0] or ""):
            head = _link_head(falsified[0])
        elif falsified:
            head = "falsified" + (f" at {falsified[0]}" if falsified[0] else "")
            from ._called_text import split_witness
            head = split_witness(head)[0]
        else:
            # the weakest line: proven only when every line is proven
            head = min((ln.split()[0] for ln in lines if ln.split()
                        and ln.split()[0] in _STRENGTH),
                       key=_STRENGTH.__getitem__, default=_verdict(main))
            head = "unknown" if head == "skipped" else head
        out[id(main)] = [f"  {main.name}  {main.statement}   {head}", *lines]
    out["used"] = used
    return out


#: a chained comparison's witness: the link, its comparison, then the
#: point and what was found there
_LINK = re.compile(r"link \d+: (.+?): (.+)$", re.S)


def _link_head(witness: str) -> str:
    """A chained comparison's falsified headline from its witness
    (`link 1: 0 < f(x): x = -30: 0 vs -1.0`): the comparison that
    failed and the point, `falsified: 0 < f(x) fails at x = -30`. The
    link's number stays in the witness on the line below."""
    found = _LINK.match(witness)
    comparison, rest = found.group(1), found.group(2)
    from ._called_text import split_witness
    point = split_witness(rest)[0]
    return f"falsified: {comparison} fails at {point}"


def _folded(main, under: list) -> bool:
    """Whether `main` is a probe that stood in for an undecided derive,
    with a `[float]` row under it carrying its draws
    (`conjecture._fold_stand_in_draws`): the claim then prints one
    computation line, that row's."""
    return _ran(_own(main)["route"]) and any(
        (c.meta or {}).get("mathema.family") == _COMPUTATION for c in under)


def _own(main) -> dict:
    """A claim row's own finding over non-empty inputs: `route`,
    `verdict`, `note` and `counterexample`, from
    `meta["mathema.mathematics"]` when its empty-input line falsified
    it (its counterexample is then that line's), else the row's own."""
    meta = main.meta or {}
    if meta.get("mathema.empty_input"):
        found = meta.get("mathema.mathematics") or {}
        return {"route": found.get("route"), "note": found.get("note"),
                "verdict": (found.get("verdict") or "unknown").split(":", 1)[0],
                "counterexample": None}
    return {"route": main.route, "note": main.note, "verdict": _verdict(main),
            "counterexample": main.counterexample}


def _folded_detail(main, c, count_words) -> str:
    """The one computation line of a folded stand-in: the draws, any gap
    the stand-in's passes fell within, then the stand-in's counterexample
    and the `[float]` row's, where they have one."""
    parts = []
    if c.n:
        parts.append(count_words(c.n, (c.meta or {}).get("mathema.drawn")))
    own = _own(main)
    parts += [g for note, verdict in ((own["note"], own["verdict"]),
                                      (c.note, _verdict(c)))
              for g in (note or "").split("; ")
              if _WITHIN.search(g) and verdict != "falsified"]
    found = [cx for cx in (own["counterexample"], c.counterexample) if cx]
    if found:
        parts.append("counterexample " + "; and ".join(dict.fromkeys(found)))
    return "; ".join(parts)


def _extras(p) -> list:
    """The warnings a claim's `let` bindings carry, and the stratum a
    falsification indicts, each on its own line under the claim's line."""
    out = [" " * 28 + f"warning: {said}"
           for said in (p.meta or {}).get("mathema.let_warning") or ()]
    stratum = getattr(p, "stratum", None) or {}
    parts = []
    if stratum.get("mathematics"):
        parts.append(f"mathematics {stratum['mathematics']}")
    if stratum.get("cause"):
        parts.append(stratum["cause"])
    elif stratum.get("blame"):
        parts.append(f"blame {stratum['blame']}")
    if parts:
        out.append(" " * 28 + f"[{', '.join(parts)}]")
    return out


def _detail(p, count_words) -> str:
    verdict = _verdict(p)
    if verdict == "holds" and p.n:
        # a pass within the tolerance always prints its gap
        gaps = [c for c in (p.note or "").split("; ") if _WITHIN.search(c)]
        return "; ".join([count_words(p.n, (p.meta or {}).get("mathema.drawn")),
                          *gaps])
    if verdict in ("proven", "holds") and (p.route or "").endswith(":within_float64"):
        from .records import within_float64_words
        return within_float64_words(p.meta)
    if verdict == "falsified" and p.counterexample:
        correction = (p.meta or {}).get("mathema.correction")
        unrun = (p.meta or {}).get("mathema.not_reproduced")
        return (f"counterexample {p.counterexample}"
                + (" (uncorroborated)" if unrun else "")  # :draft
                + (f"\n{correction}" if correction else ""))
    if verdict in ("unknown", "skipped") and p.note:
        return p.note
    return ""
