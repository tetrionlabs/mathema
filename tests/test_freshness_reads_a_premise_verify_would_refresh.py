# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record resting on a premise that `verify` checks again first is not
read as current.

`fpkg.mod.f` rests on the claim `nonneg` of `fpkg.mod.g` as a premise,
and does not call it. Once `g` is edited so the claim no longer holds,
verify checks `g` again, writes its record, and then finds the premise
`f` rests on moved, so it checks `f` again too. The freshness reader,
which checks and writes nothing, does not read `f` as current. On the
project as first recorded, every key reads current.
"""
import json
import os
import subprocess
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SOURCE = '''
def g(x: float) -> float:
    return x * x


def f(x: float) -> float:
    return x + 1.0
'''

_CLAIMS = """
fpkg.mod.g:
  claims:
    - name: nonneg
      statement: 'for x in [-5,5], f(x) >= 0'
fpkg.mod.f:
  claims:
    - name: above_one
      statement: 'assuming fpkg.mod.g.nonneg holds, for x in [0,5], f(x) >= 1'
"""


def _project(tmp_path) -> dict:
    (tmp_path / "fpkg").mkdir()
    (tmp_path / "fpkg" / "__init__.py").write_text("")
    (tmp_path / "fpkg" / "mod.py").write_text(textwrap.dedent(_SOURCE))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "f.claims.yaml").write_text(textwrap.dedent(_CLAIMS))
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
    return dict(_run(tmp_path, env, f"""
        import json
        from mathema.verify import verify_project
        result = verify_project({str(tmp_path)!r})
        print(json.dumps([[k["key"], k["why"]] for k in result.keys]))
        """))


def read_freshness(tmp_path, env) -> dict:
    return _run(tmp_path, env, f"""
        import json
        from mathema._freshness import read_freshness
        found = read_freshness({str(tmp_path)!r})
        print(json.dumps({{k: [r.state, r.why, list(r.triggers), r.detail]
                          for k, r in found.items()}}))
        """)


def test_a_recorded_project_resting_on_a_premise_reads_current(tmp_path):
    env = _project(tmp_path)
    verify_whys(tmp_path, env)
    found = read_freshness(tmp_path, env)
    assert {k: r[0] for k, r in found.items()} == {
        "fpkg.mod.g": "current", "fpkg.mod.f": "current"}


def test_a_premise_verify_checks_first_keeps_the_record_from_reading_current(
        tmp_path):
    env = _project(tmp_path)
    verify_whys(tmp_path, env)
    (tmp_path / "fpkg" / "mod.py").write_text(textwrap.dedent(
        _SOURCE.replace("return x * x", "return x * x - 1.0")))
    found = read_freshness(tmp_path, env)
    assert found["fpkg.mod.g"][0] == "not current"
    state, _why, triggers, detail = found["fpkg.mod.f"]
    assert state == "not current"
    assert triggers == ["premises"]
    assert "fpkg.mod.g" in detail
    whys = verify_whys(tmp_path, env)
    assert whys["fpkg.mod.f"] != "fresh"
