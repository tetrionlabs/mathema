# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Calls whose effect turns on an argument, and types a branch test
seems to fix, are read only as far as the source settles them.

- sympy's functions read a text argument as code (`sympify`), so a call
  that may pass text is unknown;
- `pandas.to_datetime`, `pandas.date_range`, `pandas.Timestamp` and
  `numpy.datetime64` given "now" or "today" read the clock, and given
  text that is not a literal are unknown;
- `Decimal` arithmetic and its rounding methods set the thread's
  context flags, a write to shared state, and rest on the default
  context;
- a name a match pattern binds, or a walrus binds in the test, is not
  narrowed, and `isinstance` fixes a type that a subclass could change
  only for the language's own value types; `type(x) is T` fixes it;
- `dataclasses.replace`, `functools.update_wrapper`, a `defaultdict`
  lookup, `inspect.signature(..., eval_str=True)`, formatting a date
  (by the locale), `pandas.read_pickle` and `numpy.load(...,
  allow_pickle=True)` are not pure."""
import dataclasses
import datetime
import decimal
import functools
import inspect
from collections import defaultdict

import pytest

from mathema._examine import examine

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sympy = pytest.importorskip("sympy")

STATE: list = []


class Lies:
    def upper(self):
        STATE.append(1)
        return "X"


def sym_simplify(s: str):
    return sympy.simplify(s)


def sym_expand(s):
    return sympy.expand(s)


def sym_on_symbol(n: int):
    x = sympy.Symbol("x")
    return sympy.expand((x + 1) ** n)


def np_now():
    return np.datetime64("now")


def pd_today():
    return pd.to_datetime("today")


def pd_range_now():
    return pd.date_range(end="now", periods=2)


def pd_ts_now():
    return pd.Timestamp("now")


def pd_text(s: str):
    return pd.to_datetime(s)


def pd_fixed():
    return pd.Timestamp("2026-01-01")


def dec_quant(d: decimal.Decimal):
    return d.quantize(decimal.Decimal("0.1"))


def dec_div(d: decimal.Decimal):
    return d / 3


def matched(v):
    match v:
        case str() as s:
            return s.upper()
    return ""


def walrus(v):
    if isinstance(v, str) and (v := Lies()):
        return v.upper()
    return ""


def subclassable(v):
    if isinstance(v, datetime.date):
        return v.isoformat()
    return ""


def exact_type(v):
    if type(v) is str:
        return v.upper()
    return ""


@dataclasses.dataclass
class P:
    x: int = 0


def dc_replace(p: P):
    return dataclasses.replace(p, x=1)


def update_wrapper(f, g):
    return functools.update_wrapper(f, g)


def dd_lookup(d: defaultdict):
    return d["k"]


def sig_eval(f):
    return inspect.signature(f, eval_str=True)


def date_format(d: datetime.date):
    return f"{d:%A}"


def read_pickle(p: str):
    return pd.read_pickle(p)


def np_load_pickle(p: str):
    return np.load(p, allow_pickle=True)


def np_load_plain(p: str):
    return np.load(p)


def _not_pure(fn) -> bool:
    e = examine(fn)
    return bool(e.writes or e.unknown_writes or e.unknowns)


@pytest.mark.parametrize("fn", [sym_simplify, sym_expand, matched, walrus,
                                subclassable, dc_replace, update_wrapper,
                                dd_lookup, sig_eval, date_format,
                                read_pickle, np_load_pickle],
                         ids=lambda f: f.__name__)
def test_what_the_source_does_not_settle_is_not_pure(fn):
    assert _not_pure(fn), fn.__name__


@pytest.mark.parametrize("fn", [np_now, pd_today, pd_range_now, pd_ts_now],
                         ids=lambda f: f.__name__)
def test_now_and_today_read_the_clock(fn):
    e = examine(fn)
    assert any(s.effect == "env.clock" for s in e.hidden_reads), \
        (e.hidden_reads, e.unknowns)


def test_text_that_may_say_now_is_unknown():
    assert examine(pd_text).unknowns


def test_a_fixed_date_is_pure():
    e = examine(pd_fixed)
    assert not (e.hidden_reads or e.writes or e.unknowns), e


@pytest.mark.parametrize("fn", [dec_quant, dec_div], ids=lambda f: f.__name__)
def test_decimal_rounding_sets_the_context_flags(fn):
    e = examine(fn)
    assert any(s.effect == "state.write" for s in e.writes), e.writes
    assert "decimal's default context" in e.assumes


def test_sympy_on_a_symbol_and_a_number_is_pure():
    e = examine(sym_on_symbol)
    assert not (e.writes or e.unknowns or e.unknown_writes), e.unknowns


def test_an_exact_type_test_fixes_the_type():
    e = examine(exact_type)
    assert not (e.writes or e.unknowns or e.unknown_writes), e.unknowns


def test_numpy_load_without_pickles_only_reads_the_file():
    e = examine(np_load_plain)
    assert e.hidden_reads and not (e.writes or e.unknowns), e
