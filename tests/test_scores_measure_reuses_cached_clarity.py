# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`measure` reuses a function's clarity from the per-function cache
when nothing its clarity is computed from moved, and the measurement is
the same as one taken with the cache off.

The scratch project has five functions, one calling another. Each
measurement runs in its own process, with the engine's entry point
(`clarity.score.score_function`) wrapped to record which functions it
scored and whether a wall-clock cap fired while it did. The caps are
raised far above what the engine needs here, so the results do not
depend on the machine's load, and a run in which a cap fired anyway is
reported as such.

- Measured with the cache off, then twice with it on, the three
  measurements are the same document; the second cached run scores
  nothing, and the run with the cache off writes no cache.
- After an edit to one function, only that function and the function
  calling it are scored again, and the measurement is the one an
  uncached run gives.
- A changed clarity definition or mathema version scores every function
  again.
- A corrupt entry, or one of another layout, is read as a miss.
- A result computed while a cap fired is not stored.
- A measurement that ignores what is not current reads the cache and
  writes nothing under `.mathema`, so a function whose entry is
  missing is scored again on every such run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SOURCE = '''
"""Prices and their parts, for a small shop."""

FACTOR = 3


def double(x: float) -> float:
    """Twice x."""
    return 2.0 * x


def outer(x: float) -> float:
    """Twice x, plus one."""
    return double(x) + 1.0


def scaled(x: float) -> float:
    """x times the shop's factor."""
    return FACTOR * x


def clip(x: float) -> float:
    """x, or 10 when x is above 10."""
    if x > 10.0:
        return 10.0
    return x


def bare(xs: list) -> int:
    """How many items xs holds."""
    n = 0
    for _ in xs:
        n += 1
    return n
'''

_CLAIMS = """
smpkg.mod.double:
  claims:
    - name: doubles
      statement: 'for x in [0,5], f(x) == 2*x'
smpkg.mod.outer:
  claims:
    - name: above_one
      statement: 'for x in [0,5], f(x) >= 1'
smpkg.mod.scaled:
  claims:
    - name: nonneg
      statement: 'for x in [0,5], f(x) >= 0'
smpkg.mod.clip:
  claims:
    - name: at_most_ten
      statement: 'for x in [0,20], f(x) <= 10'
"""

KEYS = {"smpkg.mod.bare", "smpkg.mod.clip", "smpkg.mod.double",
        "smpkg.mod.outer", "smpkg.mod.scaled"}
CACHE = os.path.join(".mathema", "cache")

#: wall-clock caps far above what the engine needs on this project
CAPS = {"MATHEMA_FAST_TIMEOUT": "600", "MATHEMA_EXTENSIVE_TIMEOUT": "600",
        "MATHEMA_BADGES_STEP_TIMEOUT": "600"}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "shop"
    (root / "smpkg").mkdir(parents=True)
    (root / "smpkg" / "__init__.py").write_text('"""A small shop."""\n')
    (root / "smpkg" / "mod.py").write_text(textwrap.dedent(_SOURCE))
    (root / "claims").mkdir()
    (root / "claims" / "s.claims.yaml").write_text(textwrap.dedent(_CLAIMS))
    return root


def measured(root, *, cache: bool = True, before: str = "",
             cap: str | None = None, ignore_current: bool = False) -> tuple[dict, set]:
    """The measurement document of the project at `root`, taken in its
    own process after running `before`, and the keys the engine scored.
    A cap is counted as fired while the engine scores the key `cap`; a
    run in which any other cap fired fails."""
    out = root.parent / f"{root.name}-measurement.json"
    script = before + "\n" + textwrap.dedent(f"""
        import json
        import mathema.scores.clarity.score as clarity
        from mathema._timeout import _WallClockExpired
        from mathema.scores.measure import measure
        scored, capped = [], []
        engine = clarity.score_function
        def spy(fn, *args, **kwargs):
            key = fn.__module__ + "." + fn.__qualname__
            scored.append(key)
            fired = _WallClockExpired.fired
            try:
                return engine(fn, *args, **kwargs)
            finally:
                if _WallClockExpired.fired != fired:
                    capped.append(key)
                if key == {cap!r}:
                    _WallClockExpired.fired += 1
        clarity.score_function = spy
        m = measure({str(root)!r}, targets=["smpkg"], cache={cache!r},
                    clean_commit=lambda root: "c0ffee",
                    ignore_current={ignore_current!r})
        with open({str(out)!r}, "w") as fh:
            json.dump({{"measurement": m.to_dict(), "scored": scored,
                       "capped": capped}}, fh)
        """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, str(root)]),
               PYTHONDONTWRITEBYTECODE="1", **CAPS)
    run = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    with open(out) as fh:
        doc = json.load(fh)
    assert doc["capped"] == [], f"a wall-clock cap fired scoring {doc['capped']}"
    return doc["measurement"], set(doc["scored"])


def store_bytes(root) -> dict:
    store = root / ".mathema"
    return {str(p.relative_to(store)): p.read_bytes()
            for p in sorted(store.rglob("*")) if p.is_file()}


def entries(root) -> list:
    base = root / CACHE
    return sorted(p for p in base.rglob("*.json")) if base.exists() else []


def _edit(root, old: str, new: str) -> None:
    path = root / "smpkg" / "mod.py"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_a_cached_measurement_is_the_same_document_as_an_uncached_one(project):
    uncached, scored = measured(project, cache=False)
    assert scored == KEYS
    assert entries(project) == []
    filled, scored = measured(project)
    assert scored == KEYS
    assert len(entries(project)) >= len(KEYS)
    warm, scored = measured(project)
    assert scored == set()
    assert filled == uncached
    assert warm == uncached


def test_an_edit_misses_only_the_edited_function_and_its_caller(project):
    measured(project)
    _edit(project, "return 2.0 * x", "return x + x")
    head, scored = measured(project)
    assert scored == {"smpkg.mod.double", "smpkg.mod.outer"}
    uncached, _ = measured(project, cache=False)
    assert head == uncached


def test_a_changed_constant_misses_only_its_reader(project):
    measured(project)
    _edit(project, "FACTOR = 3", "FACTOR = 4")
    head, scored = measured(project)
    assert scored == {"smpkg.mod.scaled"}
    uncached, _ = measured(project, cache=False)
    assert head == uncached


@pytest.mark.parametrize("before", [
    "import mathema.scores.clarity.score as s; s.DEFINITION = 'clarity@other'",
    "import mathema; mathema.__version__ = '0.0.0+other'",
], ids=["definition", "mathema version"])
def test_a_changed_definition_or_mathema_version_misses_every_function(project, before):
    measured(project)
    _, scored = measured(project, before=before)
    assert scored == KEYS


@pytest.mark.parametrize("spoil", [
    lambda doc: "{ not json",
    lambda doc: json.dumps({**doc, "schema": "another-layout@9"}),
    lambda doc: json.dumps({**doc, "score": "high"}),
], ids=["corrupt", "foreign schema", "malformed"])
def test_a_corrupt_or_foreign_entry_reads_as_a_miss(project, spoil):
    uncached, _ = measured(project, cache=False)
    measured(project)
    for path in entries(project):
        path.write_text(spoil(json.loads(path.read_text())))
    again, scored = measured(project)
    assert scored == KEYS
    assert again == uncached


def test_a_result_computed_while_a_cap_fired_is_not_stored(project):
    measured(project, cap="smpkg.mod.clip")
    _, scored = measured(project)
    assert scored == {"smpkg.mod.clip"}
    _, scored = measured(project)
    assert scored == set()


def test_a_measurement_ignoring_what_is_not_current_reads_the_cache_and_writes_nothing(project):
    measured(project)
    before = store_bytes(project)
    _, scored = measured(project, ignore_current=True)
    assert scored == set()
    _edit(project, "return 2.0 * x", "return x + x")
    _, scored = measured(project, ignore_current=True)
    assert scored == {"smpkg.mod.double", "smpkg.mod.outer"}
    assert store_bytes(project) == before
    _, scored = measured(project, ignore_current=True)
    assert scored == {"smpkg.mod.double", "smpkg.mod.outer"}
