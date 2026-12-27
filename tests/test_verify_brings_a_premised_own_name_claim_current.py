# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record `verify` has just written reads current.

A claim may call the function under test by its own name as well as by
`f`. With an `assuming` premise beside that call, the claim is checked
like the same claim spelled with `f`, and verify writes the key's
record, so the freshness reader finds it current afterwards.

A claim that writes a language (`L[...]`) is recorded under the
language dialect of the grammar. The fingerprint of the claims a record
holds, read back from its rows, is the fingerprint verify stored, so the
record does not read as written under earlier rules.
"""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap

import pytest

from mathema.conjecture import check_conjectures, claim

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

needs_language = pytest.mark.skipif(
    importlib.util.find_spec("mathema_language") is None,
    reason="needs the mathema-language package")


def g(x):
    return x + 1


@pytest.mark.parametrize("call", ["f(x)", "g(x)"])
def test_a_premised_claim_is_checked_under_either_spelling(call):
    rows = check_conjectures(g, [claim(
        f"for x in [0, 10], assuming x >= 1, {call} >= 2")])
    row = next(r for r in rows if not r.name.endswith("[float]"))
    assert row.verdict == "proven", (row.verdict, row.note)


def _project(tmp_path, source: str, claims: str) -> dict:
    (tmp_path / "fpkg").mkdir()
    (tmp_path / "fpkg" / "__init__.py").write_text("")
    (tmp_path / "fpkg" / "mod.py").write_text(textwrap.dedent(source))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "f.claims.yaml").write_text(textwrap.dedent(claims))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, str(tmp_path)]))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    return env


def _run(tmp_path, env, script: str):
    run = subprocess.run([sys.executable, "-c", textwrap.dedent(script)],
                         cwd=str(tmp_path), capture_output=True, text=True,
                         env=env)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_verify_writes_a_premised_own_name_claim_and_it_reads_current(
        tmp_path):
    env = _project(tmp_path, '''
        def g(x: float) -> float:
            return x + 1.0
        ''', """
        fpkg.mod.g:
          claims:
            - name: above_two
              statement: 'for x in [0, 10], assuming x >= 1, g(x) >= 2'
        """)
    found = _run(tmp_path, env, f"""
        import json
        from mathema.verify import verify_project
        from mathema._freshness import read_freshness
        result = verify_project({str(tmp_path)!r})
        whys = {{k["key"]: [k["why"], k.get("problems")] for k in result.keys}}
        fresh = read_freshness({str(tmp_path)!r})
        print(json.dumps([whys, {{k: r.state for k, r in fresh.items()}}]))
        """)
    whys, states = found
    assert whys["fpkg.mod.g"][0] != "internal-error", whys
    assert states == {"fpkg.mod.g": "current"}, (states, whys)


@needs_language
def test_a_record_holding_a_language_claim_reads_as_written_under_the_rules_now(
        tmp_path):
    env = _project(tmp_path, '''
        def g(s: str) -> int:
            return len(s)
        ''', """
        fpkg.mod.g:
          claims:
            - name: nonneg
              statement: 'for s in L[str], f(s) >= 0'
        """)
    found = _run(tmp_path, env, f"""
        import json
        from mathema.verify import verify_project
        from mathema.spec import (load_verified, recorded_claims,
                                  recorded_claims_fingerprint)
        from fpkg.mod import g
        verify_project({str(tmp_path)!r})
        entry = load_verified({str(tmp_path)!r})["fpkg.mod.g"]["entry"]
        print(json.dumps([
            [c.get("grammar") for c in recorded_claims(entry)],
            entry["identity"]["claims_fingerprint"],
            recorded_claims_fingerprint(entry, g)]))
        """)
    grammars, stored, read_back = found
    assert grammars == ["mathema/language"], grammars
    assert read_back == stored, (read_back, stored)
