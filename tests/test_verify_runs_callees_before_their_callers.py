# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Verify runs a function's callees before the function, so a caller's
`dependencies_current` line reads its callees' records from the same
run. Functions that call each other (a strongly connected component of
the call graph) run together, each once, in the order they were given;
everything else keeps its order unless a callee must move ahead of it.

The line's state (`mathema.chain_state`) is one of four:
`current` (every callee matches a verified record), `changed` (a
callee's code moved since its record: falsified), `pending` (a callee
has claims but no record yet: unknown, and verify fails) and
`unclaimed` (a callee has no claims: its fingerprint is tracked through
the caller's record, and the line is proven).
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from mathema.verify import call_order


def test_callees_come_before_their_callers():
    keys = ["m.top", "m.A.f", "m.A._g", "m.A._h"]
    edges = {"m.top": {"m.A.f"}, "m.A.f": {"m.A._g"}, "m.A._g": {"m.A._h"}}
    assert call_order(keys, edges) == ["m.A._h", "m.A._g", "m.A.f", "m.top"]


def test_unrelated_keys_keep_their_order():
    keys = ["a", "b", "c"]
    assert call_order(keys, {}) == ["a", "b", "c"]
    assert call_order(keys, {"a": {"c"}}) == ["c", "a", "b"]


def test_a_cycle_runs_together_each_once_in_the_given_order():
    keys = ["m.A.ping", "m.A.pong", "m.B.h", "m.A.f"]
    edges = {"m.A.ping": {"m.A.pong"}, "m.A.pong": {"m.A.ping"},
             "m.B.h": {"m.A.f"}, "m.A.f": {"m.A.ping"}}
    order = call_order(keys, edges)
    assert sorted(order) == sorted(keys)
    assert order == ["m.A.ping", "m.A.pong", "m.A.f", "m.B.h"]


def test_a_callee_outside_the_keys_orders_nothing():
    assert call_order(["a", "b"], {"a": {"z"}, "b": {"a"}}) == ["a", "b"]


def test_a_self_call_orders_nothing():
    assert call_order(["a", "b"], {"a": {"a"}}) == ["a", "b"]


def test_a_long_chain_is_ordered_without_recursion():
    n = 5000
    keys = [f"k{i}" for i in range(n)]
    edges = {f"k{i}": {f"k{i + 1}"} for i in range(n - 1)}
    assert call_order(keys, edges) == list(reversed(keys))


_CLASSES = '''\
class Shape:
    def area(self, x: float) -> float:
        return self._side(x) * self._side(x)

    def _side(self, x: float) -> float:
        return abs(x) + 1.0


def total(x: float) -> float:
    return Shape().area(x) + 1.0
'''


def _claims(root, key, statement):
    claims = root / "claims"
    claims.mkdir(exist_ok=True)
    (claims / f"{key}.claims.yaml").write_text(
        f"{key}:\n  claims:\n    - name: grows\n"
        f'      statement: "{statement}"\n      route: probe\n')


def _verify_json(root):
    script = ("import sys; from mathema.cli import main; "
              "sys.exit(main(['verify', '--root', '.', '--lenient', "
              "'--format', 'json']))")
    r = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                       capture_output=True, text=True)
    return r, json.loads(r.stdout)


@pytest.fixture
def shapes(tmp_path):
    (tmp_path / "shapes.py").write_text(_CLASSES)
    _claims(tmp_path, "shapes.total", "for x in [0, 10], f(x) >= 1")
    _claims(tmp_path, "shapes.Shape._side", "for x in [0, 10], f(x) >= 1")
    return tmp_path


def test_verify_records_a_callee_before_its_caller(shapes):
    r, out = _verify_json(shapes)
    keys = [k["key"] for k in out["keys"]]
    assert keys.index("shapes.Shape._side") < keys.index("shapes.total"), keys


def test_a_claimed_callee_verified_in_the_run_leaves_the_chain_current(shapes):
    import yaml
    r, _out = _verify_json(shapes)
    assert r.returncode == 0, r.stdout + r.stderr
    entry = yaml.safe_load((shapes / ".mathema" / "verified" /
                            "shapes.total.yaml").read_text())["shapes.total"]
    dc = next(c for c in entry["claims"] if c["name"] == "dependencies_current")
    # total reads the class Shape, whose form its record tracks; the
    # method with claims, Shape._side, has its record from this run
    assert dc["verdict"] == "proven", dc
    assert dc["meta"]["mathema.chain_state"] == "current", dc["meta"]


def test_the_four_states_of_the_chain_line(tmp_path):
    from mathema.spec import dependencies_current_probe

    claimed = {"m.claimed"}
    unclaimed = [{"key": "m.plain", "kind": "function", "form": "py:1"}]
    pending = [{"key": "m.claimed", "kind": "function", "form": "py:2"}]
    p = dependencies_current_probe(unclaimed, root=str(tmp_path),
                                   claimed=claimed)
    assert (p.verdict, p.meta["mathema.chain_state"]) == ("proven", "unclaimed")
    p = dependencies_current_probe(pending, root=str(tmp_path),
                                   claimed=claimed)
    assert (p.verdict, p.meta["mathema.chain_state"]) == ("unknown", "pending")
    assert "m.claimed" in p.note
    p = dependencies_current_probe(unclaimed + pending, root=str(tmp_path),
                                   claimed=claimed)
    assert p.meta["mathema.chain_state"] == "pending"
    p = dependencies_current_probe([], root=str(tmp_path), claimed=claimed)
    assert (p.verdict, p.meta["mathema.chain_state"]) == ("proven", "current")
