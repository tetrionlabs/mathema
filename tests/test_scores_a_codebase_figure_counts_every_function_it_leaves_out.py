# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A codebase figure pools the functions whose own figure has a reading
and says how many of the functions it counts it left out, and why.

A function whose clarity reading raised, one posing no question, and a
claimed key with no live function each read their clarity as not
measured, and the codebase clarity counts each among those left out,
with its own reason, beside those capped or with contradictory
evidence. The same holds for the codebase coverage.
"""
from __future__ import annotations

import json
import textwrap

import pytest
from mathema.scores import measure
from mathema.scores.clarity import score as clarity_score
from mathema.scores.measurement import Clarity, Score

pytestmark = pytest.mark.filterwarnings("ignore::Warning")


def _project(root):
    """Three functions in a package `lopkg` and a fourth claimed under it
    that no module defines."""
    (root / "lopkg" / "sub").mkdir(parents=True)
    (root / "lopkg" / "__init__.py").write_text("")
    (root / "lopkg" / "sub" / "__init__.py").write_text("")
    (root / "lopkg" / "a.py").write_text(
        'def f(x: float) -> float:\n    """Add one."""\n    return x + 1\n')
    (root / "lopkg" / "b.py").write_text(
        'def g(x: float) -> float:\n    """Double."""\n    return 2 * x\n')
    (root / "lopkg" / "sub" / "c.py").write_text(
        'def h(x: float) -> float:\n    """Triple."""\n    return 3 * x\n')
    (root / "claims").mkdir()
    (root / "claims" / "c.claims.yaml").write_text(textwrap.dedent("""
        lopkg.b.gone:
          claims:
            - name: gone
              statement: 'for x in [0, 10], f(x) == x'
        """))
    (root / "coverage.json").write_text(json.dumps({"files": {
        "lopkg/a.py": {"executed_lines": [1, 2, 3]},
        "lopkg/b.py": {"executed_lines": [1, 2, 3]},
        "lopkg/sub/c.py": {"executed_lines": [1, 2, 3]}}}))
    return root


@pytest.fixture
def project(tmp_path):
    return _project(tmp_path / "lo")


@pytest.fixture
def g_raises(monkeypatch):
    real = clarity_score.score_function

    def score_function(fn, *args, **kwargs):
        if fn.__name__ == "g":
            raise RuntimeError("engine bug")
        return real(fn, *args, **kwargs)
    monkeypatch.setattr(clarity_score, "score_function", score_function)


def _measured(root):
    return measure.measure(str(root), targets=["lopkg"], ignore_current=True,
                           cache=False)


def test_a_function_whose_clarity_raised_is_counted_as_left_out(g_raises, project):
    m = _measured(project)
    g = m.functions["lopkg.b.g"].scores["clarity"]
    assert (g.state, g.reason) == ("not measured", "clarity raised RuntimeError")
    profiles = [m.functions[k].clarity for k in ("lopkg.a.f", "lopkg.sub.c.h")]
    clarity = m.scores["clarity"]
    assert clarity.state == "measured"
    assert clarity.value == pytest.approx(sum(p.settled for p in profiles)
                                          / sum(p.posed for p in profiles))
    assert clarity.reason == ("measured over 2 of 4 functions; "
                              "1 where the reading raised, 1 unresolvable")


def test_a_claimed_key_with_no_live_function_is_counted_as_left_out(project):
    m = _measured(project)
    gone = m.functions["lopkg.b.gone"]
    assert gone.state == "unresolvable"
    assert m.scores["clarity"].state == "measured"
    assert m.scores["clarity"].reason == "measured over 3 of 4 functions; 1 unresolvable"
    assert m.scores["coverage"].state == "measured"
    assert m.scores["coverage"].reason == "measured over 3 of 4 functions; 1 unresolvable"


def test_every_reason_a_clarity_is_not_measured_has_its_own_count():
    said = {
        "clarity raised RuntimeError": "where the reading raised",
        "the function poses no question": "posing no question",
        f"{measure.CAPPED_REASON}: engine check": "capped",
        f"{measure.CONTRADICTED_REASON} domain": "with contradictory evidence",
    }
    for reason, label in said.items():
        assert measure._left_out(Score(None, "not measured", reason)) == label
    assert measure._left_out(Score(None, "not measured", "some other reason")) \
        == "not measured otherwise"
    assert measure._left_out(Score(0.5, "measured")) is None


def test_the_pooled_clarity_names_each_reason_it_left_out():
    one = Clarity(posed=4.0, settled=1.0, aspects={})
    got = measure._pooled([one], ["where the reading raised", "posing no question"])
    assert (got.state, got.value) == ("measured", 0.25)
    assert got.reason == ("measured over 1 of 3 functions; "
                          "1 where the reading raised, 1 posing no question")
