# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An interpreter built without its C decimal module runs the
pure-Python one, whose `Decimal` and `Context` are Python classes: a
context method or a `Decimal` method is a Python call rather than a C
call, a `Decimal` keeps its sign, digits and exponent in slots its
methods read as attributes, and a `Context` refuses an attribute it does
not define. Each reading of decimal arithmetic answers there as it does
with the C module: whether a watched block rounded, at what precision,
through which contexts' own methods, and whether its rounding is
unbounded; and a `Decimal` subclass is read by its stored digits
without calling anything the subclass defines."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

_BODIES = '''
import decimal
from decimal import Decimal


def own_context_method(x):
    ctx = decimal.Context(prec=3)
    return ctx.divide(Decimal(x), 3)


def subclassed_context_method(x):
    class Sub(decimal.Context):
        def divide(self, a, b):
            return super().divide(a, b)
    return Sub(prec=4).divide(Decimal(x), 3)


def method_given_a_context(x):
    ctx = decimal.Context(prec=5)
    return Decimal(x).sqrt(ctx)


def method_in_the_current_context(x):
    return Decimal(x).sqrt()


def entered_context(x):
    with decimal.localcontext(decimal.Context(prec=6)):
        return Decimal(x) / 3


def unbound_method_of_the_class(x):
    ctx = decimal.Context(prec=7)
    return decimal.Context.divide(ctx, Decimal(x), 3)


def rounded_operators(x):
    return Decimal(x) / 3 + Decimal("0.1")


def lowered_then_restored(x):
    decimal.getcontext().prec = 8
    v = Decimal(x) / 3
    decimal.getcontext().prec = 28
    return v


def exact_quantize(x):
    return Decimal(x).quantize(Decimal("0.01"))


def rounded_round(x):
    return round(Decimal(x) / 7, 2)


def unused_low_context(x):
    ctx = decimal.Context(prec=1)
    return Decimal(x) + 1 + 0 * len(str(ctx.prec))
'''

_READ = '''
import decimal
import json
import pure_decimal_bodies
from mathema import _contained
from mathema import _decimal_rounding as rounding

out = {"pure": "_sign" in vars(decimal.Decimal), "readings": {},
       "snapshots": {}}
for name, fn in vars(pure_decimal_bodies).items():
    if name.startswith("_") or getattr(fn, "__module__", None) \
            != "pure_decimal_bodies":
        continue
    for x in (1, 2):
        with rounding.watched(True) as watch:
            value = fn(x)
        out["readings"][f"{name}({x})"] = [
            str(value), watch.rounded, watch.reason, watch.precision,
            watch.called, watch.unbound]

# mathema's own exact reading computes in a local context of its own
from fractions import Fraction
from mathema import _linalg_eval
with rounding.watched(True) as watch:
    _linalg_eval._exact_sqrt(Fraction(2))
out["readings"]["mathema's own context"] = [
    watch.rounded, watch.reason, watch.precision, watch.called, watch.unbound]

calls = []


def recorded(name):
    held = vars(decimal.Decimal).get(name)
    if held is None or not hasattr(held, "__set__"):
        return None

    def read(self):
        calls.append(name)
        return held.__get__(self, type(self))
    return property(read, held.__set__)


Traced = type("Traced", (decimal.Decimal,), {
    n: p for n in ("_sign", "_int", "_exp", "_is_special")
    if (p := recorded(n)) is not None})
for text in ("1.5", "-0", "NaN", "-sNaN12", "Infinity", "1E+5", "-0.000"):
    calls.clear()
    try:
        read = repr(_contained.snapshot(Traced(text)))
    except _contained.NotCompared:
        read = None
    out["snapshots"][text] = [read, list(calls)]
print(json.dumps(out))
'''


def _read(directory, pure: bool) -> dict:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prelude = "import sys\nsys.modules['_decimal'] = None\n" if pure else ""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [repo, str(directory), *filter(None, [env.get("PYTHONPATH")])])
    done = subprocess.run([sys.executable, "-c", prelude + _READ],
                          capture_output=True, text=True, env=env, cwd=repo)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture(scope="module")
def read(tmp_path_factory):
    directory = tmp_path_factory.mktemp("pure_decimal")
    (directory / "pure_decimal_bodies.py").write_text(
        textwrap.dedent(_BODIES))
    return {"c": _read(directory, pure=False),
            "pure": _read(directory, pure=True)}


def test_the_pure_python_decimal_is_read_as_the_c_one_is(read):
    assert (read["c"]["pure"], read["pure"]["pure"]) == (False, True)
    assert read["pure"]["readings"] == read["c"]["readings"]


def test_a_pure_python_decimal_subclass_calls_none_of_its_slot_properties(
        read):
    # a subclass that shadows the pure-Python Decimal's slots is declined
    # by the comparison, without its properties being read
    snapshots = read["pure"]["snapshots"]
    assert snapshots and all(calls == [] for _, calls in snapshots.values()), \
        snapshots
