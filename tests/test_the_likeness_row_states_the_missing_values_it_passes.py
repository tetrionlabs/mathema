# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The likeness guard of `@enforce_domain()` lets a missing value
through whatever likeness the parameter takes: a NaN (a float, a complex,
a Decimal or a numpy floating scalar holding nan), pandas NA, pandas NaT
and a hole sentinel. Each goes on to the domain, and only a domain that
excludes the missing values (`\\ {missing}`) refuses it. Anything else is
judged by its own likeness, also when it is unequal to itself or holds
nan inside an array. The `excluded_outside_likeness[p]`
row says so: its sketch names the exemption and its `mathema.likeness`
meta lists the passed markers under `exempt`."""
import importlib.util
from decimal import Decimal

import pytest

import mathema
from mathema import claims_decorator, enforce_domain
from mathema.authoring import DomainError
from mathema.domain import MISSING, member

needs_pandas = pytest.mark.skipif(
    importlib.util.find_spec("pandas") is None,
    reason="needs pandas")

_EXEMPT = ["NA", "NaT", "missing", "nan"]


@enforce_domain()
def echo(s: str):
    return s


@enforce_domain()
def number(x: float):
    return x


@enforce_domain()
@claims_decorator("for x in [0, 1] \\ {missing}, f(x) >= 0")
def no_holes(x: float):
    return x


def _row(fn, param):
    rows = {p.name: p for p in mathema.check(fn, claims=[]).probes}
    row = rows[f"excluded_outside_likeness[{param}]"]
    assert row.verdict == "proven", row
    return row


@pytest.mark.parametrize("value", [float("nan"), Decimal("NaN"), MISSING],
                         ids=["nan", "Decimal NaN", "hole"])
def test_a_text_parameter_passes_a_missing_value(value):
    assert echo(value) is value


@needs_pandas
@pytest.mark.parametrize("fn", [echo, number], ids=["text", "number"])
def test_pandas_missing_markers_pass_the_guard(fn):
    import pandas as pd
    for value in (pd.NA, pd.NaT):
        assert fn(value) is value


@pytest.mark.parametrize("value", [float("nan"), MISSING], ids=["nan", "hole"])
def test_a_domain_that_excludes_missing_refuses_it(value):
    with pytest.raises(DomainError, match="outside its declared domain"):
        no_holes(value)


@pytest.mark.parametrize("fn, param", [(echo, "s"), (number, "x")],
                         ids=["text", "number"])
def test_the_likeness_meta_lists_the_exempt_markers(fn, param):
    assert _row(fn, param).meta["mathema.likeness"]["exempt"] == _EXEMPT


def test_the_likeness_sketch_names_the_exemption():
    sketch = _row(echo, "s").sketch
    assert "except a missing value (nan, NA, NaT or a hole)" in sketch, sketch
    assert "only a domain that excludes it refuses" in sketch, sketch


# only a real missing marker passes; anything else is judged by its
# own likeness

class _SelfUnequal:
    """An object unequal to itself that is no missing marker."""

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = object.__hash__


class NAType:
    """A class that shares only its name with pandas' NA type."""


class NaTType:
    """A class that shares only its name with pandas' NaT type."""


class _NeFloat(float):
    """A float that says it is unequal to everything, itself included."""

    def __ne__(self, other):
        return True

    __hash__ = float.__hash__


class _NanFloat(float):
    """A float subclass holding nan."""


needs_numpy = pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None, reason="needs numpy")


def _np():
    import numpy
    return numpy


# each value is made when the test runs, so numpy is needed only by the
# cases that use it
_MARKERS = [
    pytest.param(lambda: float("nan"), id="nan"),
    pytest.param(lambda: complex(float("nan"), 0.0), id="complex nan real"),
    pytest.param(lambda: complex(0.0, float("nan")), id="complex nan imag"),
    pytest.param(lambda: Decimal("NaN"), id="Decimal NaN"),
    pytest.param(lambda: Decimal("sNaN"), id="Decimal sNaN"),
    pytest.param(lambda: _NanFloat("nan"), id="float subclass nan"),
    pytest.param(lambda: MISSING, id="hole"),
    pytest.param(lambda: member("nan"), id="hole nan"),
    pytest.param(lambda: member("NA"), id="hole NA"),
    pytest.param(lambda: _np().float64("nan"), id="float64 nan", marks=needs_numpy),
    pytest.param(lambda: _np().float32("nan"), id="float32 nan", marks=needs_numpy),
    pytest.param(lambda: _np().longdouble("nan"), id="longdouble nan",
                 marks=needs_numpy),
]


@pytest.mark.parametrize("make", _MARKERS)
@pytest.mark.parametrize("fn", [echo, number], ids=["text", "number"])
def test_a_real_missing_marker_passes(fn, make):
    value = make()
    assert fn(value) is value


_IMPOSTORS = [
    pytest.param(lambda: _SelfUnequal(), id="self-unequal object"),
    pytest.param(lambda: NAType(), id="class named NAType"),
    pytest.param(lambda: NaTType(), id="class named NaTType"),
    pytest.param(lambda: _np().array([float("nan")]), id="size-1 nan array",
                 marks=needs_numpy),
    pytest.param(lambda: _np().array([[float("nan")]]), id="1x1 nan array",
                 marks=needs_numpy),
    pytest.param(lambda: _np().array(float("nan")), id="0-d nan array",
                 marks=needs_numpy),
]


@pytest.mark.parametrize("make", _IMPOSTORS)
@pytest.mark.parametrize("fn", [echo, number], ids=["text", "number"])
def test_a_value_that_only_looks_missing_is_judged_by_its_likeness(fn, make):
    with pytest.raises(DomainError, match=r" takes (text|a number)$"):
        fn(make())


def test_a_float_unequal_to_itself_is_a_number():
    assert number(_NeFloat(5.0)) == 5.0
    with pytest.raises(DomainError) as e:
        echo(_NeFloat(5.0))
    assert str(e.value) == "echo(): s=5.0 is a number; s takes text"


@enforce_domain()
@claims_decorator("for x in [0, 1], f(x) >= 0")
def unit(x: float):
    return x


@needs_numpy
def test_a_0_d_nan_array_is_refused_beside_a_range():
    np = _np()
    for value in (np.array(float("nan")), np.array([float("nan")])):
        with pytest.raises(DomainError, match=" takes a number$"):
            unit(value)


@needs_numpy
def test_the_refusals_name_what_was_given():
    np = _np()

    def refusal(value):
        with pytest.raises(DomainError) as e:
            number(value)
        return str(e.value)
    assert refusal(np.array([float("nan")])) == (
        "number(): x=array([nan]) is a sequence; x takes a number")
    assert refusal(np.array(float("nan"))) == (
        "number(): x=array(nan) is a 0-d array; x takes a number")
    assert refusal(NAType()).endswith(" is NAType; x takes a number")


def test_the_markers_are_told_without_importing_pandas():
    import subprocess
    import sys
    script = (
        "import sys\n"
        "from mathema import enforce_domain\n"
        "@enforce_domain()\n"
        "def echo(s: str):\n"
        "    return s\n"
        "class NAType:\n"
        "    pass\n"
        "echo(float('nan'))\n"
        "try:\n"
        "    echo(NAType())\n"
        "except Exception:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('a class named NAType passed')\n"
        "assert 'pandas' not in sys.modules\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr
