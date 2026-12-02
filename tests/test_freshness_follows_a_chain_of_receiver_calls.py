# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Freshness composes through calls made through a receiver as it does
through calls by name. In `f -> self._g -> self._h`, the dependency on
`_g` carries `_h` in its reach, so a change to `_h` moves the chain of
a record of `f`, exactly as `top -> g -> h` moves for a change to `h`.
"""
from __future__ import annotations

import importlib
import sys

from mathema.inventory import chain_moved, dependency_reach, function_dependencies

SRC = '''
def h(x):
    return x + {K}


def g(x):
    return h(x) * 2


def top(x):
    return g(x) + 1


class A:
    def _h(self, x):
        return x + {K}

    def _g(self, x):
        return self._h(x) * 2

    def f(self, x):
        return self._g(x) + 1
'''


def _load(tmp_path, name, k):
    (tmp_path / f"{name}.py").write_text(SRC.format(K=k))
    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(tmp_path))


def _deps(mod, fn):
    out = function_dependencies(fn)
    for d in out:
        d["key"] = d["key"].replace(mod.__name__, "M")
        for r in d.get("reaches") or []:
            r["key"] = r["key"].replace(mod.__name__, "M")
    return out


def test_the_reach_of_a_method_follows_its_receiver_calls(tmp_path):
    m = _load(tmp_path, "recv_chain_reach", 1)
    keys = [d["key"] for d in dependency_reach(m.A.f)]
    assert f"{m.__name__}.A._g" in keys, keys
    assert f"{m.__name__}.A._h" in keys, keys
    (dep,) = [d for d in function_dependencies(m.A.f)
              if d.get("kind") == "function"]
    assert [r["key"] for r in dep.get("reaches") or []] == [
        f"{m.__name__}.A._h"], dep.get("reaches")


def test_a_change_two_receiver_calls_down_moves_the_chain(tmp_path):
    one = _load(tmp_path, "recv_chain_one", 1)
    five = _load(tmp_path, "recv_chain_five", 5)
    moved_by_name = chain_moved(_deps(one, one.top), _deps(five, five.top))
    moved_by_receiver = chain_moved(_deps(one, one.A.f), _deps(five, five.A.f))
    assert moved_by_name == ["M.h"], moved_by_name
    assert moved_by_receiver == ["M.A._h"], moved_by_receiver


def test_an_unchanged_receiver_chain_does_not_move(tmp_path):
    a = _load(tmp_path, "recv_chain_same_a", 1)
    b = _load(tmp_path, "recv_chain_same_b", 1)
    assert chain_moved(_deps(a, a.A.f), _deps(b, b.A.f)) == []
