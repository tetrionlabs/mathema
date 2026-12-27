# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A TypeError that another operand's value explains (a None returned by
a call, read off an attribute, held in a module name or left as a
default) is a finding about the code, not a defect of the draw: the claim
is falsified at the drawn point, as an unannotated parameter's claim is.
An index, or a function a call reaches by any name other than the
builtin's own, that the raise blames is such an
operand too. A bool a callee's default names is no evidence of the caller's parameter:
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
        i = None
        key = "first"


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


    def get_i():
        return None


    def get_fn():
        return len


    def s1(xs):
        n = len(xs)
        return xs[CFG.i] if n else 0


    def s2(xs):
        if len(xs) > 0:
            return xs[get_i()]
        return 0


    def s3(xs):
        if len(xs) > 0:
            return xs[CFG.key]
        return 0


    def s4(x):
        if x > 1:
            return get_fn()(x)
        return x


    def s7(xs):
        return xs[len(xs) // 2.0] if xs else 0


    def n1(xs):
        i = len(xs) / 2
        return xs[i] if xs else 0


    def n2(xs):
        return xs[len(xs) / 2] if xs else 0


    OP = len


    def m7(x):
        if x > 1:
            fn = get_fn()
            return fn(x)
        return x


    def m8(x):
        if x > 1:
            return OP(x)
        return x


    def local_alias(x):
        fn = len
        if x > 1:
            return fn(x)
        return x


    def param_fn(x, fn=len):
        if x > 1:
            return fn(x)
        return x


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


@pytest.mark.parametrize("name, witness", [
    ("r1", "raised TypeError, claimed ValueError"),
    ("cap", "x = -1: returned -1.0 instead of raising")])
def test_a_raises_claim_meeting_the_wrong_raise_falsifies(mod, name, witness):
    p = _row(getattr(mod, name), "raises(f(x), ValueError)")
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert witness in str(p.counterexample), p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta


@pytest.mark.parametrize("name, text", [
    ("via2", "f(x) <= 2"),
    ("via3", "f(x, k) <= abs(x)"),
])
def test_a_callees_bool_default_does_not_narrow_the_draw(mod, name, text):
    p = _row(getattr(mod, name), text)
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert " vs " in str(p.counterexample), p.counterexample


@pytest.mark.parametrize("name, text", [
    ("s1", "f(xs) >= 0"),
    ("s2", "f(xs) >= 0"),
    ("s3", "f(xs) >= 0"),
    ("s4", "f(x) <= x"),
    ("s7", "f(xs) >= 0"),
    ("n1", "f(xs) >= 0"),
    ("n2", "f(xs) >= 0"),
])
def test_a_raise_an_index_or_a_reached_function_explains_falsifies(
        mod, name, text):
    p = _row(getattr(mod, name), text)
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert "raised TypeError" in str(p.counterexample), p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta


@pytest.mark.parametrize("name", ["m7", "m8", "local_alias", "param_fn"])
def test_a_call_through_a_name_bound_to_a_function_falsifies(mod, name):
    p = _row(getattr(mod, name), "f(x) <= x")
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert "raised TypeError" in str(p.counterexample), p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta
