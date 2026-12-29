# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The sampling plan: how a probe drew one claim's points, as a record.

A plan states the source each parameter is drawn from (a distribution,
a listed set, a language, a value held fixed), the points dispensed
before any random draw, the seed and the claim's own stream, and the
counts: points drawn, how many of them were forced, how many reached
the function. It describes the draws without listing them: the same
plan, function and claim give the same draws again
(`mathema.testing.regenerate`).

Stdlib only, and plain data in its JSON form (`to_json`, `from_json`):
dicts, lists, strings, ints, floats and None, with the non-finite
floats written as `{"float": "nan"}` and the like.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

#: the plan format this module reads and writes
FORMAT = 1
#: the version of the probe's draw code, raised whenever a draw changes
DRAWS_VERSION = 1


def draws_identity() -> str:
    """Intent:
        The identity of the draw code a plan was made by: the mathema
        version and `DRAWS_VERSION`. A replay under another identity may
        draw other points.
    """
    from . import __version__
    return f"mathema {__version__}, draws {DRAWS_VERSION}"


@dataclasses.dataclass(frozen=True)
class Source:  # :draft
    """Intent:
        How one parameter, or a sequence's elements, is drawn.

    Notes:
        `kind` is one of uniform, log-uniform, normal, set, integers,
        bool, string, language, sequence, mapping, table, matrix,
        instance, premise, held or named-set. `args` are the source's
        own numbers: `{lo, hi}` for uniform and integers, `{mean, sd}`
        for normal, `{members}` for a set (the domain, not the draws),
        `{name}` for a language, `{value}` for held. `mix` lists weighted
        parts drawn beside the base, as `(part, share)`. `forced` lists
        the values dispensed first, in order, as `(part, values)`.
    """
    kind: str
    args: Mapping = dataclasses.field(default_factory=dict)
    mix: tuple = ()
    forced: tuple = ()
    element: "Source | None" = None
    length: "Mapping | None" = None
    realised_as: "str | None" = None


@dataclasses.dataclass(frozen=True)
class SamplingPlan:  # :draft
    """Intent:
        One claim's sampling on the probe route: the sources, the seed
        and stream, the budget, and the counts.

    Notes:
        `seed` is the base seed and `stream` the claim's own seed drawn
        from it and the claim's text. `drawn` counts the loop's trials,
        `forced` of them replayed or dispensed first and `generated`
        the rest; `called` counts the points that reached the function.
        `words` is the number of 32-bit words the claim's stream used,
        the check a replay is held to. `outcomes` counts the drawn
        points by how each ended.
    """
    draws: str
    seed: int
    stream: int
    order: tuple
    sources: Mapping
    pinned: tuple
    budget: int
    lap_floor: "tuple | None"
    drawn: int
    forced: int
    generated: int
    called: int
    outcomes: Mapping
    words: int
    format: int = FORMAT


def _value_json(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return {"float": repr(v)}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (tuple, list)):
        return [_value_json(x) for x in v]
    if isinstance(v, Mapping):
        return {"map": [[_value_json(k), _value_json(x)] for k, x in v.items()]}
    return {"repr": _short_repr(v)}


def _short_repr(v: Any) -> str:
    """Intent:
        `repr(v)` when it is short, else the value's type in angle
        brackets: a plan describes its draws and does not hold a large
        or deeply nested value.
    """
    try:
        text = repr(v)
    except Exception:
        text = None
    if text is None or len(text) > 200:
        return f"<{type(v).__name__}>"
    return text


def _value_back(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_value_back(x) for x in v)
    if isinstance(v, dict):
        if "float" in v:
            return float(v["float"])
        if "map" in v:
            return {_value_back(k): _value_back(x) for k, x in v["map"]}
        return v
    return v


def _source_json(source: Source) -> dict:
    return {
        "kind": source.kind,
        "args": {k: _value_json(v) for k, v in source.args.items()},
        "mix": [[part, share] for part, share in source.mix],
        "forced": [[part, _value_json(list(values))] for part, values in source.forced],
        "element": _source_json(source.element) if source.element is not None else None,
        "length": dict(source.length) if source.length is not None else None,
        "realised_as": source.realised_as,
    }


def _source_back(data: dict) -> Source:
    return Source(
        kind=data["kind"],
        args={k: _value_back(v) for k, v in data["args"].items()},
        mix=tuple((part, share) for part, share in data["mix"]),
        forced=tuple((part, _value_back(values)) for part, values in data["forced"]),
        element=_source_back(data["element"]) if data["element"] is not None else None,
        length=dict(data["length"]) if data["length"] is not None else None,
        realised_as=data["realised_as"])


def to_json(plan: SamplingPlan) -> dict:
    """Intent:
        The plan as plain JSON data, read back by `from_json`.
    """
    return {
        "format": plan.format, "draws": plan.draws, "seed": plan.seed,
        "stream": plan.stream, "order": list(plan.order),
        "sources": {p: _source_json(s) for p, s in plan.sources.items()},
        "pinned": [[part, count] for part, count in plan.pinned],
        "budget": plan.budget,
        "lap_floor": list(plan.lap_floor) if plan.lap_floor is not None else None,
        "drawn": plan.drawn, "forced": plan.forced,
        "generated": plan.generated, "called": plan.called,
        "outcomes": _value_json(dict(plan.outcomes))["map"],
        "words": plan.words,
    }


def from_json(data: Mapping) -> SamplingPlan:
    """Intent:
        The plan `to_json` wrote.

    Raises:
        ValueError: the data is in a plan format this module does not read.
    """
    if data.get("format") != FORMAT:
        raise ValueError(f"sampling plan format {data.get('format')!r} is not "
                         f"format {FORMAT}")
    return SamplingPlan(
        format=data["format"], draws=data["draws"], seed=data["seed"],
        stream=data["stream"], order=tuple(data["order"]),
        sources={p: _source_back(s) for p, s in data["sources"].items()},
        pinned=tuple((part, count) for part, count in data["pinned"]),
        budget=data["budget"],
        lap_floor=tuple(data["lap_floor"]) if data["lap_floor"] is not None else None,
        drawn=data["drawn"], forced=data["forced"], generated=data["generated"],
        called=data["called"],
        outcomes=_value_back({"map": data["outcomes"]}), words=data["words"])


def _number(v: Any) -> str:
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e16:
        return str(int(v))
    if isinstance(v, float):
        return f"{v:g}"
    return repr(v) if isinstance(v, str) else str(v)


def _share(share: float) -> str:
    text = f"{share:g}"
    return text[1:] if text.startswith("0.") else text


def _base_text(source: Source) -> str:
    args = source.args
    if source.kind == "uniform":
        return f"U({_number(args['lo'])}, {_number(args['hi'])})"
    if source.kind == "log-uniform":
        return f"logU({_number(args['lo'])}, {_number(args['hi'])})"
    if source.kind == "normal":
        return f"N({_number(args['mean'])}, {_number(args['sd'])})"
    if source.kind == "set":
        return "U{" + ", ".join(_number(m) for m in args["members"]) + "}"
    if source.kind == "bool":
        return "U{False, True}"
    if source.kind == "integers":
        return f"U{{{_number(args['lo'])}, ..., {_number(args['hi'])}}}"
    if source.kind == "language":
        return f"L[{args['name']}]"
    if source.kind == "sequence":
        length = source.length or {}
        size = (f"len {length['fixed']}" if "fixed" in length
                else f"len {length.get('lo', 1)} to {length.get('hi', 8)}")
        element = (f"; elements {_base_text(source.element)}"
                   if source.element is not None else "")
        realised = f"; as {source.realised_as}" if source.realised_as else ""
        return f"Seq({size}{element}{realised})"
    text = args.get("text")
    return str(text) if text is not None else source.kind


def source_text(name: str, source: Source) -> str:
    """Intent:
        One parameter's source in the plan's notation: `x ~ U(0, 1)`,
        then its weighted parts (`edges at p = .3`), or `name held at
        value` for a parameter that is not drawn.
    """
    if source.kind == "held":
        return f"{name} held at {_number(source.args.get('value'))}"
    parts = [f"{name} ~ {_base_text(source)}"]
    parts += [f"{part} at p = {_share(share)}" for part, share in source.mix]
    return ", ".join(parts)


def plan_text(plan: SamplingPlan) -> str:
    """Intent:
        The plan in one line: each parameter's source in draw order,
        then the seed and the counts, as in `x ~ U(0, 1), edges at
        p = .3; seed 20260718; 200 drawn (10 forced), 196 called`.
    """
    parts = [source_text(p, plan.sources[p]) for p in plan.order
             if p in plan.sources]
    parts.append(f"seed {plan.seed}")
    forced = f" ({plan.forced} forced)" if plan.forced else ""
    parts.append(f"{plan.drawn} drawn{forced}, {plan.called} called")
    return "; ".join(parts)
