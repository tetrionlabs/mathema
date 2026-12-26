# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`measure` over targets reads each row's state as verify finds it,
when what moved lies outside the targets: a constant a targeted function
imports from another package. Measured without checking anything, the
function reading it is not current, as verify then finds it; measured
normally, verify runs first and the function is current again, graded
affected by compare."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

from mathema.scores.compare import Policy, compare
from tests.test_scores_measure_a_scratch_project import REPO, _project, measured

_VALUES = '''
"""The shop's shared values."""

FACTOR = 3
'''


def _with_outside_constant(root):
    _project(root)
    (root / "smconst").mkdir()
    (root / "smconst" / "__init__.py").write_text('"""Shared values."""\n')
    (root / "smconst" / "values.py").write_text(textwrap.dedent(_VALUES))
    path = root / "smpkg" / "mod.py"
    text = path.read_text()
    path.write_text(text.replace("FACTOR = 3\n", "from smconst.values import FACTOR\n"))
    return root


def verify_whys(root) -> dict:
    """Each key verify reports for the project, with its `why`."""
    out = root.parent / f"{root.name}-whys.json"
    script = textwrap.dedent(f"""
        import json
        from mathema.verify import verify_project
        result = verify_project({str(root)!r})
        with open({str(out)!r}, "w") as fh:
            json.dump({{k["key"]: k["why"] for k in result.keys}}, fh)
        """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, str(root)]),
               PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    with open(out) as fh:
        return json.load(fh)


def test_a_constant_edited_outside_the_targets_reads_as_verify_finds_it(tmp_path):
    root = _with_outside_constant(tmp_path / "shop")
    base = measured(root)
    assert base.functions["smpkg.mod.scaled"].state == "current"
    values = root / "smconst" / "values.py"
    values.write_text(values.read_text().replace("FACTOR = 3", "FACTOR = 4"))

    head = measured(root, ignore_current=True)
    states = {k: r.state for k, r in head.functions.items()}
    whys = verify_whys(root)
    rechecked = {k for k, why in whys.items() if why != "fresh"}
    assert rechecked == {"smpkg.mod.scaled"}
    assert {k for k, s in states.items() if s == "not current"} == rechecked
    assert "dependency" in head.functions["smpkg.mod.scaled"].why

    after = measured(root)
    assert after.functions["smpkg.mod.scaled"].state == "current"
    v = compare(base, after, Policy(), base_tree=base.identity.tree)
    graded = {f.key: f.kind for f in v.functions}
    assert graded == {"smpkg.mod.scaled": "affected"}
