# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim's draws are the same in every process.

Python randomises the hash of a string per process (PYTHONHASHSEED), so
a set of strings iterates in a different order in each run. The members
of a finite set are drawn in their sorted order, so the same claim draws
the same points in every process: here, under five hash seeds, for a
set of strings written in the claim, a `Literal` annotation and a set
of strings beside a number.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

_SCRIPT = textwrap.dedent("""
    import json
    from typing import Literal

    from mathema.claims import check_conjectures, claim

    CALLS = []


    def size(s: str) -> int:
        CALLS.append(s)
        return len(s)


    def mode(m: Literal["fast", "slow", "exact", "lazy", "eager"]) -> int:
        CALLS.append(m)
        return 1


    def scaled(s: str, x: float) -> float:
        CALLS.append((s, x))
        return x


    out = {}
    for name, fn, text in [
            ("set", size,
             'for s in {"alpha", "beta", "gamma", "delta", "eps"}, f(s) >= 3'),
            ("literal", mode, "f(m) == 1"),
            ("mixed", scaled,
             'for s in {"u", "v", "w", "q"}, for x in [0, 1], f(s, x) >= 0')]:
        CALLS.clear()
        (row,) = check_conjectures(fn, [claim(text, route="probe")])
        out[name] = [row.verdict, row.n, [repr(c) for c in CALLS]]
    print(json.dumps(out))
""")

_SEEDS = ("0", "1", "2", "3", "17")


def _draws_under(seed: str) -> dict:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-c", _SCRIPT], env=env,
                          cwd=root, capture_output=True, text=True,
                          check=True, timeout=300)
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_finite_set_of_strings_is_drawn_alike_under_every_hash_seed():
    runs = {seed: _draws_under(seed) for seed in _SEEDS}
    first = runs[_SEEDS[0]]
    for name in ("set", "literal", "mixed"):
        assert first[name][0] == "holds", first[name][:2]
        assert first[name][2], name
    for seed, draws in runs.items():
        for name in first:
            assert draws[name] == first[name], (seed, name)
