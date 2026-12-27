# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The generic probe draws the same points for the same claims.

Each case checks a few claims of one function and records the arguments
every call of that function received, in order. The golden file holds,
per case, the sha256 of those arguments, the number of calls and the
verdicts. A change to how points are drawn shows here as a changed
digest, and a change that leaves the draws alone leaves every digest as
it is.

`python -m tests.test_probe_draws_match_the_golden` rewrites the golden
file from the current draws.
"""
import hashlib
import json
import math
from pathlib import Path

import pytest

from mathema.claims import check_conjectures, claim

GOLDEN = Path(__file__).parent / "data" / "probe_draws_golden.json"

_CALLS: list = []


def _seen(*args, **kwargs):
    _CALLS.append(repr((args, sorted(kwargs.items()))))


def square(x: float) -> float:
    _seen(x)
    return x * x


def clamp01(x: float) -> float:
    _seen(x)
    return min(1.0, max(0.0, x))


def add(x: float, y: float) -> float:
    _seen(x, y)
    return x + y


def pick(n: int) -> int:
    _seen(n)
    return 2 * n


def flag(b: bool) -> int:
    _seen(b)
    return 1 if b else 0


def total(xs: list) -> float:
    _seen(xs)
    return math.fsum(xs)


def trace(a: list) -> float:
    _seen(a)
    return math.fsum(row[i] for i, row in enumerate(a))


def field(d: dict) -> float:
    _seen(d)
    return float(d["a"])


def identity(x: float) -> float:
    _seen(x)
    return x


def size(s: str) -> int:
    _seen(s)
    return len(s)


def scaled(x: float, k: int) -> float:
    _seen(x, k)
    return x * k


#: (case, function, claims); a claim is its text, or its text and the
#: keywords `claim` takes besides
CASES = [
    ("scalar", square, ["f(x) >= 0"]),
    ("real_line", square, ["for x in R, f(x) >= 0"]),
    ("interval", clamp01, ["for x in [0, 1], f(x) <= 1"]),
    ("two_parameters", add, ["f(x, y) == f(y, x)"]),
    ("two_intervals", add,
     ["for x in [0, 1], for y in [0, 1], f(x, y) == f(y, x)"]),
    ("integer_set", pick, ["for n in {1, 2, 3}, f(n) >= 2"]),
    ("string_set", size,
     ['for s in {"alpha", "beta", "gamma", "delta"}, f(s) >= 4']),
    ("integers", pick, ["for n in Z, f(n) == 2 * n"]),
    ("bool", flag, ["f(b) >= 0"]),
    ("sequence", total, ["for xs in R^n, f(xs) == sum(xs)"]),
    ("bounded_sequence", total, ["for xs in [0, 1]^n, f(xs) >= 0"]),
    ("length_premise", total,
     ["for xs in R^n, assuming dim(xs) >= 3, f(xs) == f(xs)"]),
    ("matrix", trace, ["for a in R^(n, n), f(a) == f(a)"]),
    ("premise", square, ["assuming x > 0, f(x) > 0"]),
    ("bounded_premise", square,
     ["for x in [-5, 5], assuming x > 0, f(x) > 0"]),
    ("path_bound", field, ["for d.a in [0, 1], f(d) >= 0"]),
    ("falsified_early", identity, ["for x in [0, 1], f(x) <= 0.5"]),
    ("several_claims", square,
     ["for x in [-3, 3], f(x) >= 0", "for x in [-1, 1], f(x) <= 1",
      "for x in [0, 2], f(x) == x * x"]),
    ("mixed_kinds", scaled,
     ["for x in [0, 1], for k in {1, 2}, f(x, k) == x * k"]),
    ("family", identity,
     [("d(f(x), x) >= 0", {"name": "monotonic_increasing[x]"})]),
]


def _claim(entry):
    text, extra = (entry, {}) if isinstance(entry, str) else entry
    return claim(text, route="probe", **extra)


def run_case(fn, claims) -> dict:
    """Intent:
        The digest of every call `fn` received while its claims were
        checked, the call count, and the verdicts in claim order.
    """
    _CALLS.clear()
    rows = check_conjectures(fn, [_claim(entry) for entry in claims])
    calls = list(_CALLS)
    digest = hashlib.sha256("\n".join(calls).encode("utf-8")).hexdigest()
    return {"sha256": digest, "calls": len(calls),
            "verdicts": [row.verdict for row in rows]}


def current() -> dict:
    """Intent:
        Every case's digest, call count and verdicts under the current
        draw code.
    """
    return {name: run_case(fn, claims) for name, fn, claims in CASES}


@pytest.mark.parametrize("name,fn,claims", CASES, ids=[c[0] for c in CASES])
def test_the_draws_are_the_golden_draws(name, fn, claims):
    golden = json.loads(GOLDEN.read_text())
    assert run_case(fn, claims) == golden[name], name


def test_every_case_has_a_golden():
    golden = json.loads(GOLDEN.read_text())
    assert sorted(golden) == sorted(c[0] for c in CASES)


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(current(), indent=2, sort_keys=True) + "\n")
