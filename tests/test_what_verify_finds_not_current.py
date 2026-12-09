# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""What a second `verify` finds not current, and why, after one edit
of each kind.

A scratch project is recorded once, then edited: one function's body,
a module-level constant another function reads, a callee, the text of
one verified claim, a claim added to another function, and a new
function with claims. The function no edit reaches stays current, and
so does the one whose verified claim was reworded: the verified text
is the one checked until the new text is accepted. Each key's `why` in the sweep's result and the
triggers its new record carries (`mathema.invalidated_by`) are pinned
here, so the freshness test reads the same before and after it moves.
"""
import json
import os
import subprocess
import sys
import textwrap

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BEFORE = '''
FACTOR = 3


def untouched(x: float) -> float:
    return x * 4.0


def plain(x: float) -> float:
    return 2.0 * x


def scaled(x: float) -> float:
    return FACTOR * x


def helper(x: float) -> float:
    return x + 1.0


def calls(x: float) -> float:
    return helper(x) * 2.0


def reworded(x: float) -> float:
    return x - 1.0


def extended(x: float) -> float:
    return x + 2.0
'''

_AFTER = '''
FACTOR = 4


def untouched(x: float) -> float:
    return x * 4.0


def plain(x: float) -> float:
    return x + x


def scaled(x: float) -> float:
    return FACTOR * x


def helper(x: float) -> float:
    return 1.0 + x


def calls(x: float) -> float:
    return helper(x) * 2.0


def reworded(x: float) -> float:
    return x - 1.0


def extended(x: float) -> float:
    return x + 2.0


def added(x: float) -> float:
    return x * 3.0
'''

_CLAIMS_BEFORE = """
fpkg.mod.untouched:
  claims:
    - name: quadruples
      statement: 'for x in [0,5], f(x) == 4*x'
fpkg.mod.plain:
  claims:
    - name: doubles
      statement: 'for x in [0,5], f(x) == 2*x'
fpkg.mod.scaled:
  claims:
    - name: nonneg
      statement: 'for x in [0,5], f(x) >= 0'
fpkg.mod.helper:
  claims:
    - name: above
      statement: 'for x in [0,5], f(x) >= 1'
fpkg.mod.calls:
  claims:
    - name: positive
      statement: 'for x in [0,5], f(x) >= 2'
fpkg.mod.reworded:
  claims:
    - name: below
      statement: 'for x in [0,5], f(x) <= 4'
fpkg.mod.extended:
  claims:
    - name: lower
      statement: 'for x in [0,5], f(x) >= 2.0'
"""

_CLAIMS_AFTER = _CLAIMS_BEFORE.replace(
    "f(x) <= 4'", "f(x) <= 5'").replace(
    "f(x) >= 2.0'\n", "f(x) >= 2.0'\n    - name: upper\n"
    "      statement: 'for x in [0,5], f(x) <= 7'\n") + """
fpkg.mod.added:
  claims:
    - name: triples
      statement: 'for x in [0,5], f(x) == 3*x'
"""

#: per key, verify's `why` on the run after the edits, and the
#: triggers that run writes into the key's record
EXPECTED = {
    "fpkg.mod.untouched": ("fresh", None),
    "fpkg.mod.plain": ("form changed", ["form"]),
    "fpkg.mod.scaled": ("dependency changed", ["dependency"]),
    "fpkg.mod.helper": ("form changed", ["form"]),
    "fpkg.mod.calls": ("dependency changed", ["dependency"]),
    "fpkg.mod.reworded": ("fresh", None),
    "fpkg.mod.extended": ("claims changed", ["claims"]),
    "fpkg.mod.added": ("no baseline record", []),
}


def _write(tmp_path, source: str, claims: str) -> None:
    (tmp_path / "fpkg" / "mod.py").write_text(textwrap.dedent(source))
    (tmp_path / "claims" / "f.claims.yaml").write_text(textwrap.dedent(claims))


def _project(tmp_path) -> dict:
    (tmp_path / "fpkg").mkdir()
    (tmp_path / "fpkg" / "__init__.py").write_text("")
    (tmp_path / "claims").mkdir()
    _write(tmp_path, _BEFORE, _CLAIMS_BEFORE)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, str(tmp_path)]))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    return env


def _run(tmp_path, env, script: str):
    run = subprocess.run([sys.executable, "-c", textwrap.dedent(script)],
                         cwd=str(tmp_path), capture_output=True, text=True,
                         env=env)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


def verify_whys(tmp_path, env) -> dict:
    """Each key verify reports, with its `why`."""
    return dict(_run(tmp_path, env, f"""
        import json
        from mathema.verify import verify_project
        result = verify_project({str(tmp_path)!r})
        print(json.dumps([[k["key"], k["why"]] for k in result.keys]))
        """))


def recorded_triggers(tmp_path, key: str):
    path = tmp_path / ".mathema" / "verified" / f"{key}.yaml"
    entry = yaml.safe_load(path.read_text())[key]
    return (entry.get("meta") or {}).get("mathema.invalidated_by")


def edited_project(tmp_path) -> dict:
    """The scratch project, recorded once and then edited."""
    env = _project(tmp_path)
    first = verify_whys(tmp_path, env)
    assert set(first) == set(EXPECTED) - {"fpkg.mod.added"}
    _write(tmp_path, _AFTER, _CLAIMS_AFTER)
    return env


def test_verify_reverifies_each_edited_key_and_says_why(tmp_path):
    env = edited_project(tmp_path)
    whys = verify_whys(tmp_path, env)
    assert whys == {key: why for key, (why, _t) in EXPECTED.items()}
    for key, (_why, triggers) in EXPECTED.items():
        if triggers is not None:
            assert recorded_triggers(tmp_path, key) == triggers, key
