# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`measure` names a key whose verify, run by the measurement itself,
hit an internal error.

Verify puts such a key's record back as it was and writes nothing
else, so the freshness read afterwards cannot tell it from any key that
is not current. The measurement keeps verify's error on the key's row
(`verify_failed`), and a key verify checked without error has none.
A measurement that checks nothing names no key.

The scratch project has two claimed functions and no records. The
measurement runs in its own process with the record writer made to
raise for one key.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SOURCE = '''
def good(x: float) -> float:
    """Twice x."""
    return 2.0 * x


def bad(x: float) -> float:
    """x plus one."""
    return x + 1.0
'''

_CLAIMS = """
vfpkg.mod.good:
  claims:
    - name: doubles
      statement: 'for x in [0,5], f(x) == 2*x'
vfpkg.mod.bad:
  claims:
    - name: above
      statement: 'for x in [0,5], f(x) >= 1'
"""

CAPS = {"MATHEMA_FAST_TIMEOUT": "600", "MATHEMA_EXTENSIVE_TIMEOUT": "600",
        "MATHEMA_BADGES_STEP_TIMEOUT": "600"}


def _project(tmp_path):
    root = tmp_path / "vf"
    (root / "vfpkg").mkdir(parents=True)
    (root / "vfpkg" / "__init__.py").write_text('"""Two functions."""\n')
    (root / "vfpkg" / "mod.py").write_text(textwrap.dedent(_SOURCE))
    (root / "claims").mkdir()
    (root / "claims" / "v.claims.yaml").write_text(textwrap.dedent(_CLAIMS))
    return root


def measured(root, **kwargs) -> dict:
    """The measurement document of the project at `root`, taken in its
    own process with the record writer raising for `vfpkg.mod.bad`."""
    out = root.parent / "measurement.json"
    script = textwrap.dedent(f"""
        import json
        import mathema.spec as spec
        from mathema.scores.measure import measure
        real = spec.record
        def record(rec, *args, key=None, **kw):
            if key == "vfpkg.mod.bad":
                raise RuntimeError("the record writer broke")
            return real(rec, *args, key=key, **kw)
        spec.record = record
        m = measure({str(root)!r}, targets=["vfpkg"], cache=False, **{kwargs!r})
        with open({str(out)!r}, "w") as fh:
            json.dump(m.to_dict(), fh)
        """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, str(root)]),
               PYTHONDONTWRITEBYTECODE="1", **CAPS)
    run = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    with open(out) as fh:
        return json.load(fh)


def test_the_key_verify_failed_on_carries_verify_s_error(tmp_path):
    doc = measured(_project(tmp_path))
    rows = doc["functions"]
    assert rows["vfpkg.mod.good"]["state"] == "current"
    assert rows["vfpkg.mod.good"]["verify_failed"] is None
    bad = rows["vfpkg.mod.bad"]
    assert bad["state"] != "current"
    assert "internal error" in bad["verify_failed"]
    assert "the record writer broke" in bad["verify_failed"]


def test_a_measurement_that_checks_nothing_names_no_key(tmp_path):
    doc = measured(_project(tmp_path), ignore_current=True)
    assert {k: r["verify_failed"] for k, r in doc["functions"].items()} == {
        "vfpkg.mod.good": None, "vfpkg.mod.bad": None}
