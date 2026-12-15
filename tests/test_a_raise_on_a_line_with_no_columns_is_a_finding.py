# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A raise on a line that holds the drawn value beside another operation
that can raise the same message is the code's own finding: the claim is
falsified, never a draw defect, on every Python. Where Python records no
column for the raising operation (3.10), the raise cannot be placed on the
drawn value, so it is always a finding there."""
import importlib.util
import sys
import textwrap

import pytest

from mathema.conjecture import check_conjectures, claim

FNS = '''
    def get_val():
        return 2.5


    class Cfg:
        rate = 2.5
        key = [1]
        fmt = "%d"


    CFG = Cfg()
    KEY = [1]
    D = {}


    def p1(x):
        return x.real + get_val().bit_length()


    def p2(x):
        return x.real + CFG.rate.bit_length()


    def p3(x):
        if x > 1:
            return x + len(get_val())
        return x


    def p4(x):
        if x > 1:
            return x + CFG.rate.nope
        return x


    def p5(x):
        if x > 1:
            return {x.real: 1, CFG.rate.bit_length(): 2}
        return x


    def q1(xs):
        if len(xs) > 0:
            return {xs[0]: 1, CFG.key: 2}
        return 0


    def q2(xs):
        if len(xs) > 0:
            return D.get(CFG.key, len(xs))
        return 0


    def q3(d):
        v = d.get("a", 0)
        return d[CFG.key] + v


    def q4(x):
        if x > 1:
            return CFG.fmt % CFG.key + str(x)
        return x


    def q5(x):
        if x > 1:
            return "%d" % KEY + str(x)
        return x


    def q6(xs):
        if len(xs) > 0:
            return {KEY, xs[0]}
        return 0
'''


@pytest.fixture(scope="module")
def mod(tmp_path_factory):
    path = tmp_path_factory.mktemp("lines") / "same_line_fns.py"
    path.write_text(textwrap.dedent(FNS))
    spec = importlib.util.spec_from_file_location("same_line_fns", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["same_line_fns"] = m
    spec.loader.exec_module(m)
    yield m
    sys.modules.pop("same_line_fns", None)


@pytest.mark.parametrize("name, text, raised", [
    ("p1", "f(x) >= x", "AttributeError"),
    ("p2", "f(x) >= x", "AttributeError"),
    ("p3", "f(x) <= x", "TypeError"),
    ("p4", "f(x) <= x", "AttributeError"),
    ("p5", "f(x) == x", "AttributeError"),
    ("q1", "f(xs) == 0", "TypeError"),
    ("q2", "f(xs) == 0", "TypeError"),
    ("q3", "f(d) == 0", "TypeError"),
    ("q4", "f(x) == x", "TypeError"),
    ("q5", "f(x) == x", "TypeError"),
    ("q6", "f(xs) == 0", "TypeError"),
])
def test_another_operations_raise_on_the_line_falsifies(mod, name, text, raised):
    (p,) = check_conjectures(getattr(mod, name), [claim(text, route="probe")], float_companions=False)
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert f"raised {raised}" in str(p.counterexample), p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta
