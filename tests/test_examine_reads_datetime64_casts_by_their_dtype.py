# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A cast to datetime64 of the text "now" or "today" reads the clock,
however the dtype is spelled: by name ("datetime64[ms]", "M8[ms]", the
bare "M"), by `numpy.dtypes.DateTime64DType`, or as a field of a
structured dtype; and `numpy.datetime64(b"now")` reads it from bytes.
A dtype that is not a literal may be datetime64, so a cast of such
text by one is unknown. A cast of numbers by a dtype held in a name
stays pure."""
import pytest

from mathema._examine import examine

np = pytest.importorskip("numpy")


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


def ok_numbers_by_a_name():
    dt = "float32"
    return np.array([1.0, 2.0]).astype(dt)


def _determinism(fn) -> str:
    e = examine(fn)
    if e.hidden_reads:
        return "read"
    return "unknown" if (e.unknowns or e.order_sensitive) else "proven"


CLOCK = ["t_np_bytes", "t_astype_dtype_var", "t_astype_str_var",
         "t_astype_m_generic", "t_astype_datetime64_dtype_class",
         "t_structured_field"]


@pytest.mark.parametrize("name", CLOCK)
def test_now_cast_to_datetime64_by_any_spelling_is_not_deterministic(name):
    assert _determinism(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", ["ok_numbers_by_a_name"])
def test_numbers_cast_by_a_dtype_in_a_name_stay_deterministic(name):
    fn = globals()[name]
    assert _determinism(fn) == "proven", (name, examine(fn).unknowns)
