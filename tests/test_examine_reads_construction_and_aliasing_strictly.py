# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
# ruff: noqa: E702, E731, F841
"""Building an object runs more than its `__init__`, and examine reads
each part or reports the construction unknown:

- a project dataclass is read by its generated `__init__` only when
  its class is made by `type`, it adds no `__new__`, no `__setattr__`
  (or is frozen), no field's class-level default is a descriptor with
  `__set__`, and no class defines `__del__`;
- any other project class is read by its `__init__` only when its
  metaclass adds no `__call__`, it adds no `__new__`, no `__del__`, no
  `__setattr__`, `__getattr__` or `__getattribute__`, and no class-level
  descriptor that runs code when it is stored;
- `copy.copy` and `copy.deepcopy` of an object whose class defines
  `__copy__`, `__deepcopy__` or `__reduce__`, or of an object of unknown
  type, are unknown;
- `type(name, bases, namespace)` runs the bases' `__init_subclass__`.

A constructor that may wrap its data (`numpy.array`, `pandas.Series`,
`DataFrame`, `array`, `Index`, `numpy.meshgrid`) wraps it whether the
data is given by position or by keyword; a numpy or pandas call handed
arguments through `*` or `**`, or an `out` held in a name bound to a
display, is not read as pure.

A dataclass or class with none of these is still read as pure."""
import copy
from dataclasses import dataclass, field

import pytest

from mathema._examine import examine

STATE: list = []


class Meta(type):
    def __call__(cls, *a, **k):
        STATE.append(1)
        return super().__call__(*a, **k)


@dataclass
class DMeta(metaclass=Meta):
    x: int = 0


@dataclass
class DSetattr:
    x: int = 0

    def __setattr__(self, k, v):
        STATE.append(2)
        object.__setattr__(self, k, v)


@dataclass
class DSubSetattr(DSetattr):
    y: int = 0


class Desc:
    def __set_name__(self, owner, name):
        self.name = "_" + name

    def __get__(self, obj, cls=None):
        return 0 if obj is None else getattr(obj, self.name, 0)

    def __set__(self, obj, v):
        STATE.append(3)
        obj.__dict__[self.name] = v


@dataclass
class DDesc:
    x: Desc = Desc()


class BaseNew:
    def __new__(cls, *a, **k):
        STATE.append(4)
        return super().__new__(cls)


@dataclass
class DBaseNew(BaseNew):
    x: int = 0


@dataclass
class DNew:
    x: int = 0

    def __new__(cls, *a, **k):
        STATE.append(5)
        return super().__new__(cls)


@dataclass
class DDel:
    x: int = 0

    def __del__(self):
        STATE.append(6)


class NewAndInit:
    def __new__(cls, *a):
        STATE.append(7)
        return super().__new__(cls)

    def __init__(self, *a):
        self.v = 1


class ByMeta(metaclass=Meta):
    pass


class ByMetaInit(metaclass=Meta):
    def __init__(self):
        self.v = 1


class SubInit(BaseNew):
    def __init__(self):
        self.v = 1


class Del:
    def __del__(self):
        STATE.append(8)


class DelInit:
    def __init__(self):
        self.v = 1

    def __del__(self):
        STATE.append(9)


class InitSub:
    def __init_subclass__(cls, **kw):
        STATE.append(10)


@dataclass
class Plain:
    x: int = 0
    xs: list = field(default_factory=list)


@dataclass(frozen=True)
class Frozen:
    x: int = 0


class PlainInit:
    def __init__(self):
        self.v = 1


class Bare:
    pass


def d_meta():
    return DMeta().x


def d_setattr():
    return DSetattr().x


def d_sub_setattr():
    return DSubSetattr().y


def d_desc():
    return DDesc(5).x


def d_base_new():
    return DBaseNew().x


def d_new():
    return DNew().x


def d_del():
    DDel()
    return 1


def c_new_and_init():
    return NewAndInit().v


def c_meta_call():
    return ByMeta()


def c_meta_call_init():
    return ByMetaInit().v


def c_base_new_sub_init():
    return SubInit().v


def c_del():
    Del()
    return 1


def c_del_init():
    return DelInit().v


def c_ctor_via_name():
    k = NewAndInit
    return k()


def c_make_class_type():
    return type("K", (InitSub,), {})


def ok_plain():
    return Plain().x + len(Plain(1).xs)


def ok_frozen():
    return Frozen(2).x


def ok_plain_init():
    return PlainInit().v


def ok_bare():
    return Bare()


def _state(fn) -> str:
    e = examine(fn)
    if e.writes or e.unknown_writes:
        return "write"
    return "unknown" if e.unknowns else "proven"


DATACLASS_MORE = ["d_meta", "d_setattr", "d_sub_setattr", "d_desc",
                  "d_base_new", "d_new", "d_del"]
CLASS_MORE = ["c_new_and_init", "c_meta_call", "c_meta_call_init",
              "c_base_new_sub_init", "c_del", "c_del_init", "c_ctor_via_name"]
PLAIN = ["ok_plain", "ok_frozen", "ok_plain_init", "ok_bare"]


@pytest.mark.parametrize("name", DATACLASS_MORE)
def test_a_dataclass_built_by_more_than_its_generated_init_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", CLASS_MORE)
def test_a_class_built_by_more_than_its_init_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


def test_making_a_class_with_type_runs_its_bases_init_subclass():
    assert _state(c_make_class_type) != "proven"


@pytest.mark.parametrize("name", PLAIN)
def test_a_plain_dataclass_or_class_is_still_built_purely(name):
    fn = globals()[name]
    assert _state(fn) == "proven", (name, examine(fn).unknowns)



class SetAttr:
    def __init__(self):
        self.x = 1

    def __setattr__(self, k, v):
        STATE.append(11)
        object.__setattr__(self, k, v)


class SubSetAttr(SetAttr):
    def __init__(self):
        super().__init__()


class SetDesc:
    def __get__(self, o, t=None):
        return 0

    def __set__(self, o, v):
        STATE.append(12)


class WithSetDesc:
    x = SetDesc()

    def __init__(self):
        self.x = 1


class GetattrInit:
    def __init__(self):
        self.y = self.missing

    def __getattr__(self, n):
        STATE.append(13)
        return 0


class Copyable:
    def __init__(self):
        self.v = 1

    def __copy__(self):
        STATE.append(14)
        return Copyable()

    def __deepcopy__(self, memo):
        STATE.append(15)
        return Copyable()


class ReadOnlyProperty:
    def __init__(self):
        self.v = 1

    @property
    def doubled(self):
        return 2 * self.v


def h_setattr():
    return SetAttr().x


def h_sub_setattr():
    return SubSetAttr().x


def h_set_descriptor():
    return WithSetDesc().x


def h_getattr_init():
    return GetattrInit().y


def h_copy():
    return copy.copy(Copyable()).v


def h_deepcopy():
    return copy.deepcopy(Copyable()).v


def h_deepcopy_unknown(obj):
    return copy.deepcopy(obj)


def ok_read_only_property():
    return ReadOnlyProperty().v


def ok_copy_list(xs: list):
    return copy.copy(xs)


HOOKED = ["h_setattr", "h_sub_setattr", "h_set_descriptor", "h_getattr_init",
          "h_copy", "h_deepcopy", "h_deepcopy_unknown"]


@pytest.mark.parametrize("name", HOOKED)
def test_a_class_whose_stores_or_copies_run_its_own_code_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", ["ok_read_only_property", "ok_copy_list"])
def test_a_read_only_property_or_a_list_copy_is_still_pure(name):
    fn = globals()[name]
    assert _state(fn) == "proven", (name, examine(fn).unknowns)

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")


def p_series_pos_copy(a: np.ndarray):
    s = pd.Series(a, None, None, None, False)
    s.iloc[0] = 9.0


def p_df_pos_copy(m: np.ndarray):
    df = pd.DataFrame(m, None, None, None, False)
    df.iloc[0, 0] = 9.0


def p_pd_array_copy_false(a: np.ndarray):
    x = pd.array(a, copy=False)
    x[0] = 9.0


def p_df_dict_copy_false(a: np.ndarray):
    df = pd.DataFrame({"x": a}, copy=False)
    df.iloc[0, 0] = 9.0


def p_method_take_out(a: np.ndarray, b: np.ndarray):
    a.take([0, 1], 0, b)


def p_method_clip_out(a: np.ndarray, b: np.ndarray):
    a.clip(0, 1, b)


def p_method_cumsum_out(a: np.ndarray, b: np.ndarray):
    a.cumsum(0, None, b)


def p_method_round_out(a: np.ndarray, b: np.ndarray):
    a.round(0, b)


def p_ufunc_reduce_out(m: np.ndarray, b: np.ndarray):
    np.add.reduce(m, 0, None, b)


def p_ufunc_accumulate_out(a: np.ndarray, b: np.ndarray):
    np.add.accumulate(a, 0, None, b)


def p_ufunc_reduceat_out(a: np.ndarray, b: np.ndarray):
    np.add.reduceat(a, [0, 2], 0, None, b)


def p_out_tuple(a: np.ndarray, b: np.ndarray):
    np.add(a, 1, out=(b,))


def p_ma_array(a: np.ndarray):
    x = np.ma.array(a)
    x[0] = 9.0


def p_require(a: np.ndarray):
    x = np.require(a)
    x[0] = 9.0


def p_meshgrid(a: np.ndarray):
    x = np.meshgrid(a, copy=False)[0]
    x[0] = 9.0


def ok_series_copied(a: np.ndarray):
    s = pd.Series(a, None, None, None, True)
    return s.sum()


def ok_method_sum(a: np.ndarray):
    return a.sum(0) + a.clip(0, 1).sum() + a.take([0], 0).sum()


ALIASING = ["p_series_pos_copy", "p_df_pos_copy", "p_pd_array_copy_false",
            "p_df_dict_copy_false", "p_method_take_out", "p_method_clip_out",
            "p_method_cumsum_out", "p_method_round_out", "p_ufunc_reduce_out",
            "p_ufunc_accumulate_out", "p_ufunc_reduceat_out", "p_out_tuple",
            "p_ma_array", "p_require", "p_meshgrid"]


@pytest.mark.parametrize("name", ALIASING)
def test_a_call_that_aliases_or_writes_its_argument_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", ["ok_series_copied", "ok_method_sum"])
def test_a_copy_or_a_method_with_no_out_is_still_pure(name):
    fn = globals()[name]
    assert _state(fn) == "proven", (name, examine(fn).unknowns)


def w_method_sum_out(a: np.ndarray, b: np.ndarray):
    return a.sum(0, None, b)


def test_an_out_passed_by_position_to_a_tabled_method_is_a_write():
    # ndarray.sum's `out` is its third parameter past the receiver,
    # read from its signature or, where python reads none, from the
    # effect table's layout
    assert _state(w_method_sum_out) == "write", examine(w_method_sum_out)


def u_void_getfield(v: np.void):
    return v.getfield(np.int8, 0)


def test_a_numpy_method_with_no_signature_and_no_layout_is_unknown():
    import inspect

    from mathema import _effect_table
    with pytest.raises((TypeError, ValueError)):
        inspect.signature(np.void.getfield)
    assert "numpy.void#getfield" not in _effect_table.SIGNATURES
    assert _state(u_void_getfield) == "unknown", examine(u_void_getfield)


# the data an aliasing constructor wraps, given by keyword, and any
# argument it is handed through `*` or `**`, or an `out` held in a name
# that holds a display

def q_series_kwargs(a: np.ndarray):
    s = pd.Series(a, **{"copy": False})
    s.iloc[0] = 9.0


def q_series_kwargs_var(a: np.ndarray):
    kw = {"copy": False}
    s = pd.Series(a, **kw)
    s.iloc[0] = 9.0


def q_series_data_kw(a: np.ndarray):
    s = pd.Series(data=a, copy=False)
    s.iloc[0] = 9.0


def q_df_data_kw(m: np.ndarray):
    df = pd.DataFrame(data=m, copy=False)
    df.iloc[0, 0] = 9.0


def q_series_star(a: np.ndarray):
    args = (a, None, None, None, False)
    s = pd.Series(*args)
    s.iloc[0] = 9.0


def q_out_kwargs(a: np.ndarray, b: np.ndarray):
    np.add(a, 1, **{"out": b})


def q_out_var_tuple(a: np.ndarray, b: np.ndarray):
    o = (b,)
    np.add(a, 1, out=o)


def q_out_positional_var_tuple(a: np.ndarray, b: np.ndarray):
    o = (b,)
    np.add(a, 1, *o)


HANDED = ["q_series_kwargs", "q_series_kwargs_var", "q_series_data_kw",
          "q_df_data_kw", "q_series_star", "q_out_kwargs", "q_out_var_tuple",
          "q_out_positional_var_tuple"]


@pytest.mark.parametrize("name", HANDED)
def test_data_by_keyword_or_arguments_handed_through_star_are_not_pure(name):
    assert _state(globals()[name]) != "proven", name


TALLY = np.zeros(1)


def astype_copy_false_by_position_on_a_global(x: int) -> int:
    r = TALLY.astype(np.float64, "K", "unsafe", True, False)
    r[0] += 1.0
    return x + int(r[0] > 40)


def astype_copy_false_by_position(a: np.ndarray):
    r = a.astype(np.float64, "K", "unsafe", True, False)
    r[0] = 1.0
    return r


def test_astype_given_copy_false_by_position_aliases_its_receiver():
    # `copy` is astype's fifth parameter past the receiver: False hands
    # back the array itself when the dtype matches
    assert _state(astype_copy_false_by_position) == "write", \
        examine(astype_copy_false_by_position)


def test_a_global_changed_through_a_positional_copy_false_is_not_proven():
    from mathema.conjecture import check_conjectures, claim
    TALLY[0] = 0.0
    (p,) = check_conjectures(astype_copy_false_by_position_on_a_global, [
        claim("for x in {1, 2, 3}, f(x) == x")])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)


def test_a_tabled_layout_marks_copy_as_aliasing_and_out_as_a_write():
    # an argument given for a parameter its layout does not mark is
    # unknown, so each mark names a parameter of the layout
    from mathema import _effect_table
    for name, (layout, marks, _versions) in _effect_table.SIGNATURES.items():
        params = {w.lstrip("*") for w in layout if w not in ("/", "*")}
        assert set(marks) <= params, (name, set(marks) - params)
        assert marks.get("copy", "aliasing") == "aliasing", name
        assert marks.get("out", "write") == "write", name
        assert "like" not in marks and "type" not in marks, name
