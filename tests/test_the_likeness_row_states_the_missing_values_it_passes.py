# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The likeness guard of `@enforce_domain()` lets a missing value
through whatever likeness the parameter takes: a NaN (any value unequal
to itself, a Decimal NaN), pandas NA, pandas NaT and a hole sentinel.
Each goes on to the domain, and only a domain that excludes the missing
values (`\\ {missing}`) refuses it. The `excluded_outside_likeness[p]`
row says so: its sketch names the exemption and its `mathema.likeness`
meta lists the passed markers under `exempt`."""
import importlib.util
from decimal import Decimal

import pytest

import mathema
from mathema import claims_decorator, enforce_domain
from mathema.authoring import DomainError
from mathema.domain import MISSING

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
