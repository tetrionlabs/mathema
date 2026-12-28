# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
# ruff: noqa: E702, E731, F841
"""Cases an independent review ran for real, each one an effect examine
must not read as pure:

- a class built by `__new__` alone (`numpy.random.SeedSequence()`, a bit
  generator with no seed) is not read as a plain value: it may read
  fresh entropy;
- every sympy callable, method and comparison given what may be text
  is unknown, since sympy reads text as code;
- a name a nested function rebinds through `nonlocal`, a lambda or a
  generator expression reads after the name is rebound, or an import
  rebinds, is not narrowed;
- `in` against a float, `list.sort`, a generator given to `min`, and a
  numpy object array over `Decimal` values set the context's flags;
- a cast to a datetime64 `numpy.dtype`, a `DatetimeIndex` and
  `numpy.busday_offset` given "now" or "today" read the clock;
- `pandas.DataFrame` and `Series` over an array with `copy=False`, a
  positional `out` of a numpy function, `numpy.nditer` and an einsum
  view are writes to the array;
- `json.dumps(..., cls=...)` runs the encoder class it is given."""
import json
import math  # noqa: F401
import random  # noqa: F401
from decimal import Decimal

import pytest

from mathema._examine import examine

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sympy = pytest.importorskip("sympy")
from sympy import Symbol  # noqa: E402

STATE: list = []
X = Symbol("x")
TEXT = "x + 1"
G = "a"


class Lies:
    def upper(self):
        STATE.append(1)
        return "X"


LIES = Lies()


class Enc(json.JSONEncoder):
    def encode(self, o):
        STATE.append(1)
        return "{}"


def g_seedseq():
    return int(np.random.SeedSequence().entropy % 1000003)


def g_pcg():
    return np.random.Generator(np.random.PCG64()).random()


def g_mt():
    return np.random.Generator(np.random.MT19937()).random()


def s_sin(s: str):
    return sympy.sin(s)


def s_diff(s: str):
    return X.diff(s)


def s_lt(s: str):
    return X < s


def s_eq_method(s: str):
    return X.equals(s)


def s_coeff(s: str):
    return (X + 1).coeff(s)


def s_lambda(s: str):
    return sympy.Lambda(X, s)


def s_piecewise(s: str):
    return sympy.Piecewise((s, True))


def s_abs(s: str):
    return sympy.Abs(s)


def s_integrate(s: str):
    return sympy.integrate(s, X)


def s_S(s: str):
    return sympy.S(s)


def s_limit(s: str):
    return sympy.limit(s, X, 0)


def s_xreplace(s: str):
    return X.xreplace({X: s})


def s_series(s: str):
    return sympy.series(s, X)


def s_max(s: str):
    return sympy.Max(s, 1)


def s_nsimplify(s: str):
    return sympy.nsimplify(s)


def s_local_text(n: int):
    t = "x+" + str(n)
    return sympy.simplify(t)


def s_fstring(n: int):
    return sympy.simplify(f"{n}")


def s_from_float_text(f: float):
    return sympy.simplify(repr(f))


def s_dict_value(d: dict):
    return sympy.simplify(d["k"])


def s_getattr_text(o):
    return sympy.simplify(o.text)


def s_matrix_kw(s: str):
    return sympy.Matrix(1, 1, [s])


def s_subs_kw(s: str):
    return X.subs({X: s})


def s_eq_compare(s: str):
    return sympy.Eq(X, 1).subs(X, s)


def s_polys(s: str):
    return sympy.Poly(X, X).eval(s)


def s_contains(s: str):
    return sympy.Interval(0, 1).contains(s)


def s_ge(s: str):
    return sympy.Integer(1) >= s


def s_mod(s: str):
    return sympy.Mod(s, 2)


def isn_nonlocal(x, y):
    if isinstance(x, str):
        def g():
            nonlocal x
            x = y
        g()
        return x.upper()
    return 0


def typeis_nonlocal(x, y):
    if type(x) is str:
        def g():
            nonlocal x
            x = y
        g()
        return x.upper()
    return 0


def typeis_genexpr(x, y):
    if type(x) is str:
        g = (x.upper() for _ in [0])
        x = y
        return list(g)
    return 0


def typeis_lambda(x, y):
    if type(x) is str:
        g = lambda: x.upper()
        x = y
        return g()
    return 0


def typeis_class_body(x, y):
    if type(x) is str:
        class K:
            nonlocal x
        return x.upper()
    return 0


def typeis_import_as(x, y):
    if type(x) is str:
        from test_examine_reads_review_cases_strictly import LIES as x
        return x.upper()
    return 0


def d_in(d: Decimal):
    return d in (1.5, 2.5)


def d_np_sum(d: Decimal):
    return np.sum(np.array([d, d], dtype=object))


def d_np_mul(d: Decimal):
    return np.array([d], dtype=object) * 3


def d_list_sort(d: Decimal):
    xs = [d, 1.5]
    xs.sort()
    return xs


def d_min_gen(d: Decimal):
    return min(x for x in [d, 1.5])


def t_astype_dtypeobj():
    return np.array(["now"]).astype(np.dtype("datetime64[s]"))


def t_dtindex():
    return pd.DatetimeIndex(["now"])


def t_today_np_busday():
    return np.busday_offset("today", 0, roll="forward")


def v_df_wrap(a: np.ndarray):
    df = pd.DataFrame(a.reshape(2, 2), copy=False)
    df.iloc[0, 0] = 9


def v_series_wrap(a: np.ndarray):
    s = pd.Series(a, copy=False)
    s.iloc[0] = 9


def v_cumsum_out(a: np.ndarray):
    np.cumsum(a, 0, None, a)


def v_clip_out(a: np.ndarray):
    np.clip(a, 0, 1, a)


def v_sum_out(a: np.ndarray):
    np.sum(a.reshape(2, 2), 0, None, a[:2])


def v_take_out(a: np.ndarray):
    np.take(a, [1, 0], 0, a[:2]) if False else np.take(a, [1, 0], None, a[2:])


def v_nditer(a: np.ndarray):
    with np.nditer(a, op_flags=[["readwrite"]]) as it:
        for x in it:
            x[...] = 9


def v_diag_write(a: np.ndarray):
    np.einsum("ii->i", a.reshape(2, 2))[...] = 9


def e_json_cls():
    return json.dumps({}, cls=Enc)


def _state(fn) -> str:
    e = examine(fn)
    if e.writes or e.unknown_writes:
        return "write"
    return "unknown" if e.unknowns else "proven"


def _determinism(fn) -> str:
    e = examine(fn)
    if e.hidden_reads:
        return "read"
    return "unknown" if (e.unknowns or e.order_sensitive) else "proven"


ENTROPY = ['g_seedseq', 'g_pcg', 'g_mt']
SYMPY_TEXT = ['s_sin', 's_diff', 's_lt', 's_eq_method', 's_coeff', 's_lambda', 's_piecewise', 's_abs', 's_integrate', 's_S', 's_limit', 's_xreplace', 's_series', 's_max', 's_nsimplify', 's_local_text', 's_fstring', 's_from_float_text', 's_dict_value', 's_getattr_text', 's_matrix_kw', 's_subs_kw', 's_eq_compare', 's_polys', 's_contains', 's_ge', 's_mod']
REBOUND = ['isn_nonlocal', 'typeis_nonlocal', 'typeis_genexpr', 'typeis_lambda', 'typeis_class_body', 'typeis_import_as']
DECIMAL = ['d_in', 'd_np_sum', 'd_np_mul', 'd_list_sort', 'd_min_gen']
CLOCK = ['t_astype_dtypeobj', 't_dtindex', 't_today_np_busday']
ARRAY_WRITES = ['v_df_wrap', 'v_series_wrap', 'v_cumsum_out', 'v_clip_out', 'v_sum_out', 'v_take_out', 'v_nditer', 'v_diag_write']
CALLBACKS = ['e_json_cls']


@pytest.mark.parametrize("name", ENTROPY)
def test_a_class_built_by_new_alone_is_not_deterministic(name):
    assert _determinism(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", SYMPY_TEXT)
def test_sympy_given_what_may_be_text_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", REBOUND)
def test_a_name_rebound_where_the_test_cannot_see_is_not_narrowed(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", DECIMAL)
def test_decimal_values_compared_or_reduced_set_the_flags(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", CLOCK)
def test_now_and_today_through_dtypes_and_indexes_read_the_clock(name):
    assert _determinism(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", ARRAY_WRITES)
def test_writes_through_views_and_outputs_change_the_array(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", CALLBACKS)
def test_a_class_given_to_json_is_run(name):
    assert _state(globals()[name]) != "proven", name
