# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
# ruff: noqa: E702, E714, E721, E731, F811, F841
"""Cases where a call's effect turns on what an argument holds, or on
a type a test seems to fix, each run for real by an independent review.
examine must not read any of them as pure:

- sympy reads text as code, so a display, a container, a starred
  argument, an operand of a sympy object or a method argument that may
  hold text is unknown, unless its elements are known not to be text;
- "now" or "today" inside a display, in text a date type parses, or text
  cast to datetime64 reads the clock, and such text that is not a
  literal is unknown;
- Decimal unary operators, comparisons with a float, augmented
  assignment, the constructor from anything but a literal decimal text
  or an int, and round, abs, sum, divmod, max, min, sorted, format and
  statistics over Decimal set the context flags;
- an `isinstance` test fixes a type only for a type no class can extend
  or for one of the language's own value types, the latter under an
  assumption the proof records; a name a nested function reads can be
  rebound after the test, and fixes nothing; `type(x) is T` on a local
  that nothing rebinds fixes the type;
- shuffling an argument, a positional ufunc output past its inputs, and
  a view (expand_dims, split, moveaxis, real, astype with copy=False, an
  ndarray over a buffer) written through change the argument."""
import contextlib  # noqa: F401
import decimal  # noqa: F401
import enum
import random  # noqa: F401
from decimal import Decimal  # noqa: F401

import pytest

from mathema._examine import examine

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sympy = pytest.importorskip("sympy")
sfy = sympy.sympify
sp = sympy

STATE: list = []
G = "a"
WHEN = "today"


class Lies(str):
    def upper(self):
        STATE.append(1)
        return "X"


class LiesL(list):
    def copy(self):
        STATE.append(1)
        return []


class Plain:
    def upper(self):
        STATE.append(1)
        return "X"


def f():
    global G
    G = Plain()


def s_list(xs: list):
    return sympy.sympify(xs)


def s_list_lit(s: str):
    return sympy.sympify([s])


def s_tuple_lit(s: str):
    return sympy.simplify((s,))


def s_dict_lit(s: str):
    return sympy.sympify({"a": s})


def s_elem(xs: list):
    return sympy.simplify(xs[0])


def s_int_typed(n: int):
    return sympy.simplify(n)


def s_str_of(o: int):
    return sympy.simplify(str(o))


def s_format(o: int):
    return sympy.simplify("{}".format(o))


def s_percent(o: int):
    return sympy.simplify("%s" % o)


def s_join(xs: list):
    return sympy.simplify("".join(xs))


def s_alias(s: str):
    return sfy(s)


def s_alias2(s: str):
    return sp.expand(s)


def s_subs(s: str):
    x = sympy.Symbol("x")
    return (x + 1).subs(x, s)


def s_matrix(s: str):
    return sympy.Matrix([s])


def s_eq(s: str):
    return sympy.Eq(sympy.Symbol("x"), s)


def s_var_typed_float(f: float):
    return sympy.simplify(f)


def s_obj(o: object):
    return sympy.simplify(o)


def s_bytes(b: bytes):
    return sympy.simplify(b)


def s_upper(s: str):
    return sympy.simplify(s.upper())


def s_symbol_mul(s: str):
    return sympy.Symbol("x") * s


def s_kw(s: str):
    return sympy.simplify(expr=s)


def s_star(xs: list):
    return sympy.simplify(*xs)


def s_simplify_list(xs: list):
    return sympy.simplify(xs)


def s_matrix_list(xs: list):
    return sympy.Matrix(xs)


def s_expand_tuple(xs: tuple):
    return sympy.expand(xs)


def s_simplify_dict(xs: dict):
    return sympy.simplify(xs)


def t_arg(s: str):
    return pd.Timestamp(s)


def t_var():
    t = "now"
    return pd.Timestamp(t)


def t_list():
    return pd.to_datetime(["now"])


def t_np_arg(s: str):
    return np.datetime64(s)


def t_np_list():
    return np.array(["today"], dtype="datetime64[D]")


def t_series():
    return pd.Series(["now"]).astype("datetime64[ns]")


def t_daterange_end():
    return pd.date_range(end="today", periods=2)


def t_concat():
    return pd.Timestamp("no" + "w")


def t_fstr():
    w = "now"
    return pd.Timestamp(f"{w}")


def t_period():
    return pd.Period("now", freq="D")


def t_np_astype():
    return np.array(["now"]).astype("datetime64[s]")


def t_tdelta():
    return pd.Timestamp("2020-01-01") - pd.Timestamp("now")


def t_upper():
    return pd.Timestamp("NOW")


def t_mod_const():
    return pd.Timestamp(WHEN)


def d_neg(d: Decimal):
    return -d


def d_pos(d: Decimal):
    return +d


def d_abs(d: Decimal):
    return abs(d)


def d_round(d: Decimal):
    return round(d, 2)


def d_round0(d: Decimal):
    return round(d)


def d_lt_float(d: Decimal):
    return d < 1.5


def d_eq_float(d: Decimal):
    return d == 1.5


def d_aug(d: Decimal):
    x = d
    x += Decimal("0.1234567890123456789012345678901")
    return x


def d_sum(d: Decimal):
    return sum([d, d, Decimal("1e-40")])


def d_format(d: Decimal):
    return f"{d:.2f}"


def d_format_call(d: Decimal):
    return format(d, ".2f")


def d_ctor_bad(s: str):
    try:
        return Decimal(s)
    except Exception:
        return None


def d_ctor_float(f: float):
    return Decimal(f)


def d_max(d: Decimal):
    return max(d, Decimal("1.00000000000000000000000000000001") + 0)


def d_pow(d: Decimal):
    return d ** 2


def d_divmod(d: Decimal):
    return divmod(d, Decimal(3))


def d_mod(d: Decimal):
    return d % Decimal("0.7")


def d_sorted(d: Decimal):
    return sorted([d, 1.5])


def d_from_call(s: str):
    return Decimal(s) / 3


def d_method_sqrt(d: Decimal):
    return d.sqrt()


def d_method_add(d: Decimal):
    return d.__add__(Decimal("1e-40"))


def d_compare(d: Decimal):
    return d.compare(Decimal(1.5))


def d_ctor_ctx(s: str):
    return decimal.Context(prec=3).create_decimal(s)


def d_fsum(d: Decimal):
    import statistics
    return statistics.mean([d, Decimal(1)])


def alias_isinst(x):
    y = x
    if isinstance(y, str):
        return x.upper()
    return None


def alias_isinst_rev(x):
    if isinstance(x, str):
        y = x
        return y.upper()
    return None


def type_in(x):
    if type(x) in (str, int):
        return x.upper()
    return None


def type_eq(x):
    if type(x) == str:
        return x.upper()
    return None


def type_is_then_rebind(x, z):
    if type(x) is str:
        x = z
        return x.upper()
    return None


def type_is_or(x):
    if type(x) is str or x:
        return x.upper()
    return None


def type_is_not_else(x):
    if type(x) is not str:
        return None
    else:
        return x.upper()


def type_is_not_return(x):
    if type(x) is not str:
        return None
    return x.upper()


def issub(x):
    if issubclass(type(x), str):
        return x.upper()
    return None


def issub_cls(c):
    if issubclass(c, str):
        return c.upper("a")
    return None


def isinst_tuple_plain(x):
    if isinstance(x, (str, Plain)):
        return x.upper()
    return None


def type_is_loop(xs: list):
    out = []
    x = xs[0]
    if type(x) is str:
        for y in xs:
            x = y
            out.append(x.upper())
    return out


def type_is_nested_def(x, z):
    if type(x) is str:
        def g():
            return x.upper()
        x = z
        return g()
    return None


def type_is_while(x, zs: list):
    if type(x) is str:
        i = 0
        while i < 1:
            r = x.upper()
            x = zs[0]
            i += 1
        return x.upper()
    return None


def type_shadow(x):
    type = lambda v: str
    if type(x) is str:
        return x.upper()
    return None


def type_is_attr(o):
    if type(o.v) is str:
        return o.v.upper()
    return None


def type_is_elem(xs: list):
    if type(xs[0]) is str:
        return xs[0].upper()
    return None


def type_not_not(x):
    if not not type(x) is str:
        return x.upper()
    return None


def type_isnt_and(x, y):
    if not (type(x) is not str and y):
        return x.upper()
    return None


def isinst_list_copy(x):
    if isinstance(x, list):
        return x.copy()
    return None


def type_is_try(x, z):
    if type(x) is str:
        try:
            x = z
        except Exception:
            pass
        return x.upper()
    return None


def type_is_with(x, z):
    import contextlib
    if type(x) is str:
        with contextlib.nullcontext(z) as x:
            return x.upper()
    return None


def type_is_for_target(x, zs: list):
    if type(x) is str:
        for x in zs:
            pass
        return x.upper()
    return None


def type_is_comp(x, zs: list):
    if type(x) is str:
        return [x.upper() for x in zs]
    return None


def type_is_global(x):
    global G
    if type(G) is str:
        f()
        return G.upper()
    return None


def type_is_del(x, z):
    if type(x) is str:
        del x
        x = z
        return x.upper()
    return None


def type_is_augassign(x, z):
    if type(x) is str:
        x += z
        return x.upper()
    return None


def type_is_star(x, zs: list):
    if type(x) is str:
        a, *x = zs
        return x.upper()
    return None


def type_is_tuple_unpack(x, z):
    if type(x) is str:
        x, y = z, 1
        return x.upper()
    return None


def assert_narrow(x):
    assert type(x) is str
    return x.upper()


def r_mod(xs: list):
    random.shuffle(xs)


def r_inst(xs: list):
    random.Random(0).shuffle(xs)


def r_np(a: np.ndarray):
    np.random.default_rng(0).shuffle(a)


def r_np_legacy(a: np.ndarray):
    np.random.RandomState(0).shuffle(a)


def r_np_permuted_out(a: np.ndarray):
    np.random.default_rng(0).permuted(a, out=a)


def v_astype_nocopy(a: np.ndarray):
    b = a.astype(a.dtype, copy=False); b[0] = 99; return 0


def v_np_expand(a: np.ndarray):
    b = np.expand_dims(a, 0); b[0, 0] = 99; return 0


def v_np_split(a: np.ndarray):
    b = np.split(a, 2)[0]; b[0] = 99; return 0


def v_np_moveaxis(a: np.ndarray):
    b = np.moveaxis(a, 0, 0); b[0] = 99; return 0


def v_np_real(a: np.ndarray):
    b = np.real(a); b[0] = 99; return 0


def v_out_positional(a: np.ndarray):
    np.add(a, 1, a); return 0


def v_np_negative_out(a: np.ndarray):
    np.negative(a, a); return 0


def v_ndarray_ctor_buffer(a: np.ndarray):
    b = np.ndarray(a.shape, a.dtype, a); b[0] = 99; return 0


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


SYMPY_TEXT = ['s_list', 's_list_lit', 's_tuple_lit', 's_dict_lit', 's_elem', 's_str_of', 's_format', 's_percent', 's_join', 's_alias', 's_alias2', 's_subs', 's_matrix', 's_eq', 's_obj', 's_bytes', 's_upper', 's_symbol_mul', 's_kw', 's_star', 's_simplify_list', 's_matrix_list', 's_expand_tuple', 's_simplify_dict']
SYMPY_NUMBERS = ['s_int_typed', 's_var_typed_float']
CLOCK = ['t_arg', 't_var', 't_list', 't_np_arg', 't_np_list', 't_series', 't_daterange_end', 't_concat', 't_fstr', 't_period', 't_np_astype', 't_tdelta', 't_upper', 't_mod_const']
DECIMAL = ['d_neg', 'd_pos', 'd_abs', 'd_round', 'd_round0', 'd_lt_float', 'd_eq_float', 'd_aug', 'd_sum', 'd_format', 'd_format_call', 'd_ctor_bad', 'd_ctor_float', 'd_max', 'd_pow', 'd_divmod', 'd_mod', 'd_sorted', 'd_from_call', 'd_method_sqrt', 'd_method_add', 'd_compare', 'd_ctor_ctx', 'd_fsum']
NARROWING = ['alias_isinst', 'alias_isinst_rev', 'type_in', 'type_eq', 'type_is_then_rebind', 'type_is_or', 'type_is_not_else', 'type_is_not_return', 'issub', 'issub_cls', 'isinst_tuple_plain', 'type_is_loop', 'type_is_nested_def', 'type_is_while', 'type_shadow', 'type_is_attr', 'type_is_elem', 'type_not_not', 'type_isnt_and', 'type_is_try', 'type_is_with', 'type_is_for_target', 'type_is_comp', 'type_is_global', 'type_is_del', 'type_is_augassign', 'type_is_star', 'type_is_tuple_unpack', 'assert_narrow']
SHUFFLE_AND_VIEWS = ['r_mod', 'r_inst', 'r_np', 'r_np_legacy', 'r_np_permuted_out', 'v_astype_nocopy', 'v_np_expand', 'v_np_split', 'v_np_moveaxis', 'v_np_real', 'v_out_positional', 'v_np_negative_out', 'v_ndarray_ctor_buffer']


@pytest.mark.parametrize("name", SYMPY_TEXT)
def test_sympy_given_what_may_be_text_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", SYMPY_NUMBERS)
def test_sympy_given_numbers_is_pure(name):
    assert _state(globals()[name]) == "proven", name


@pytest.mark.parametrize("name", CLOCK)
def test_now_and_today_however_written_are_not_deterministic(name):
    assert _determinism(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", DECIMAL)
def test_decimal_flag_setting_is_not_state_safe(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", NARROWING)
def test_a_type_the_source_does_not_fix_is_not_trusted(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", SHUFFLE_AND_VIEWS)
def test_shuffles_outputs_and_views_change_the_argument(name):
    assert _state(globals()[name]) == "write", name


def test_an_isinstance_test_of_a_value_type_records_its_assumption():
    # a list subclass could override copy; the claim's domain is read as
    # fixing the type, as an annotation is, and the proof says so
    e = examine(isinst_list_copy)
    assert not (e.writes or e.unknowns or e.unknown_writes), e.unknowns
    assert any("isinstance" in a for a in e.assumes), e.assumes


ENUM_CALLS: list = []


class HookedColour(enum.Enum):
    RED = 1
    BLUE = 2

    def __getattribute__(self, n):
        if n == "value":
            ENUM_CALLS.append(n)
            if len(ENUM_CALLS) > 50:
                return 0
        return object.__getattribute__(self, n)


class CountingEnum(enum.Enum):
    A = 1
    B = 2

    @property
    def twice(self):
        ENUM_CALLS.append(1)
        return self.value * 2 if len(ENUM_CALLS) < 50 else -1


class _NamedAsEnum:
    __module__ = "enum"

    @property
    def q(self):
        ENUM_CALLS.append(1)
        return 1 if len(ENUM_CALLS) < 50 else -1


class MixedInEnum(_NamedAsEnum, enum.Enum):
    A = 1
    B = 2


def enum_mixin_named_enum(c: MixedInEnum) -> int:
    return c.q


def enum_hooked_value(c: HookedColour) -> int:
    return c.value.bit_length()


def enum_property_read(c: CountingEnum) -> int:
    return c.twice


@pytest.mark.parametrize("fn", [enum_hooked_value, enum_property_read,
                                enum_mixin_named_enum],
                         ids=lambda f: f.__name__)
def test_an_enum_member_read_that_runs_code_is_not_proven(fn):
    # the class's `__getattribute__`, or the property, counts every read
    # in a list every call shares
    from mathema.conjecture import check_conjectures, claim
    ENUM_CALLS.clear()
    (p,) = check_conjectures(fn, [claim("f(c) >= 1")])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)
