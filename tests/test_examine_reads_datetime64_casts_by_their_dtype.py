# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A cast to datetime64 of the text "now" or "today" reads the clock,
however the dtype is spelled: by name ("datetime64[ms]", "M8[ms]", the
bare "M"), by `numpy.dtypes.DateTime64DType`, or as a field of a
structured dtype, given by keyword or by position, to a constructor,
`astype`, `to_numpy` or `fromiter`; and `numpy.datetime64(b"now")`
reads it from bytes. A `*_like` fill takes its template's dtype, which
may be datetime64, so a fill with such text is unknown.
A dtype that is not a literal may be datetime64, so a cast of such
text by one is unknown. A cast by a literal or module-level dtype that
is not datetime64 stays deterministic."""
import pytest

from mathema._examine import examine

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")


def t_np_bytes():
    return str(np.datetime64(b"now"))


def t_astype_dtype_var():
    dt = np.dtype("datetime64[ms]")
    return np.array(["now"]).astype(dt)


def t_astype_str_var():
    dt = "datetime64[ms]"
    return np.array(["now"]).astype(dt)


def t_astype_m_generic():
    return np.array(["now"]).astype("M")


def t_astype_datetime64_dtype_class():
    return np.array(["now"]).astype(np.dtypes.DateTime64DType)


def t_structured_field():
    return np.array([("now",)], dtype=[("a", "M8[ms]")])


def pd_series_positional_dtype():
    return pd.Series(["now"], None, "datetime64[ns]")


def t_array_positional_dtype():
    return np.array(["now"], "M8[ms]")


def t_asarray_positional_dtype():
    return np.asarray(["now"], "datetime64[ms]")


def pd_to_numpy_dtype():
    return pd.Series(["now"]).to_numpy(dtype="datetime64[ns]")


def t_fromiter():
    return np.fromiter(iter(["now"]), "M8[ms]")


def t_full_like_template():
    return np.full_like(np.array(["2020"], dtype="M8[ms]"), "now")


def ok_literal_dtype():
    return np.array([1.0, 2.0]).astype("float32")


def ok_module_level_type():
    return np.array(["1.5"]).astype(np.float32)


def _determinism(fn) -> str:
    e = examine(fn)
    if e.hidden_reads:
        return "read"
    return "unknown" if (e.unknowns or e.order_sensitive) else "proven"


CLOCK = ["t_np_bytes", "t_astype_dtype_var", "t_astype_str_var",
         "t_astype_m_generic", "t_astype_datetime64_dtype_class",
         "t_structured_field", "pd_series_positional_dtype",
         "t_array_positional_dtype", "t_asarray_positional_dtype",
         "pd_to_numpy_dtype", "t_fromiter", "t_full_like_template"]


@pytest.mark.parametrize("name", CLOCK)
def test_now_cast_to_datetime64_by_any_spelling_is_not_deterministic(name):
    assert _determinism(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", ["ok_literal_dtype", "ok_module_level_type"])
def test_a_cast_by_a_dtype_that_is_not_datetime64_stays_deterministic(name):
    fn = globals()[name]
    assert _determinism(fn) == "proven", (name, examine(fn).unknowns)
