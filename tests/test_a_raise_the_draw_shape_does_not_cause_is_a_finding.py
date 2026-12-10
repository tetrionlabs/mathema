# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A TypeError that another operand's value explains (a None returned by
a call, read off an attribute, held in a module name or left as a
default) is a finding about the code, not a defect of the draw: the claim
is falsified at the drawn point, as an unannotated parameter's claim is.
A bool a callee's default names is no evidence of the caller's parameter:
it is drawn as a number, and a number result past the claim falsifies."""
import importlib.util
import sys
import textwrap

import pytest

from mathema.conjecture import check_conjectures, claim

FNS = '''
    LIMIT = None


    class _Cfg:
        limit = None


    CFG = _Cfg()


    def get_limit():
        return None


    def r1(x):
        return min(x, get_limit())


    def cap(x):
        if x > 1:
            return min(x, get_limit())
        return x


    def capg(x):
        return x if x < LIMIT else LIMIT


    def capc(x):
        return x if x < CFG.limit else 0


    def clamp(x, lo=None):
        return max(x, lo)


    def capo(oo):
        if oo > 1:
            return min(oo, get_limit())
        return oo


    def g(v=False):
        return 2 * v


    def via2(x):
        return g(x)


    def scale(v, factor=True):
        return v * factor


    def via3(x, k):
        return scale(x, k)
'''


@pytest.fixture(scope="module")
def mod(tmp_path_factory):
    path = tmp_path_factory.mktemp("operands") / "other_operand_fns.py"
    path.write_text(textwrap.dedent(FNS))
    spec = importlib.util.spec_from_file_location("other_operand_fns", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["other_operand_fns"] = m
    spec.loader.exec_module(m)
    yield m
    sys.modules.pop("other_operand_fns", None)


def _row(fn, text):
    (p,) = check_conjectures(fn, [claim(text, route="probe")])
    return p


@pytest.mark.parametrize("name, text", [
    ("cap", "f(x) <= x"),
    ("cap", "cap(x) <= x"),
    ("capg", "f(x) <= x"),
    ("capc", "f(x) <= x"),
    ("clamp", "f(x) <= x"),
    ("capo", "f(oo) <= oo"),
])
def test_a_none_another_operand_holds_falsifies(mod, name, text):
    p = _row(getattr(mod, name), text)
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert "raised TypeError" in str(p.counterexample), p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta


@pytest.mark.parametrize("name", ["r1", "cap"])
def test_a_raises_claim_meeting_the_wrong_raise_falsifies(mod, name):
    p = _row(getattr(mod, name), "raises(f(x), ValueError)")
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert "raised TypeError, claimed ValueError" in str(p.counterexample), \
        p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta


@pytest.mark.parametrize("name, text", [
    ("via2", "f(x) <= 2"),
    ("via3", "f(x, k) <= abs(x)"),
])
def test_a_callees_bool_default_does_not_narrow_the_draw(mod, name, text):
    p = _row(getattr(mod, name), text)
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert " vs " in str(p.counterexample), p.counterexample
