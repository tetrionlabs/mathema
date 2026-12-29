# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A parameter declared `for_each` on `@enforce_domain` gets a
`for_each[p]` row: one call on a collection gives, at each
position, what the call on that element alone gives. The probe draws
collections from the parameter's declared domain (the empty and the
one-element collection always, then longer ones) and falsifies with the
collection where the two differ, where the result is not a collection
of the same length, or where the call raises on the collection and not
on its elements. Collections are drawn as a list, a tuple, a numpy array
and a pandas Series, each where its library is installed. The
`excluded_outside_likeness[p]` row records, as data, the likenesses the
guard admits for p, the collections a for_each parameter takes and the
coercions it takes."""
import math

import pytest

import mathema
from mathema import enforce_domain

np = pytest.importorskip("numpy")


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def scale(x: float):
    return 2 * np.asarray(x)


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def scale_by_repeating(x: float):
    return 2 * x


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def total(x: float):
    return np.sum(x)


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def demean(x: float):
    return np.asarray(x) - np.mean(x)


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def root(x: float):
    return math.sqrt(x)


@enforce_domain({"x": (0.0, 1.0)})
def plain(x: float):
    return 2 * x


def _rows(fn):
    return {p.name: p for p in mathema.check(fn, claims=[]).probes}


def test_a_function_applied_for_each_element_holds():
    row = _rows(scale)["for_each[x]"]
    assert row.verdict in ("holds", "proven"), (row.verdict, row.counterexample,
                                                row.note)


def test_the_draws_count_forced_and_generated_apart():
    row = _rows(scale)["for_each[x]"]
    draws = row.meta["mathema.for_each_draws"]
    assert set(draws) == {"forced", "generated"}
    assert draws["forced"] >= 2
    assert draws["generated"] >= 1


def test_a_sum_is_not_for_each():
    row = _rows(total)["for_each[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample


def test_demeaning_keeps_the_length_and_is_not_for_each():
    row = _rows(demean)["for_each[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample


def test_list_repetition_is_not_for_each():
    row = _rows(scale_by_repeating)["for_each[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "length" in str(row.counterexample)


def test_a_raise_on_the_collection_falsifies():
    row = _rows(root)["for_each[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "raised" in str(row.counterexample)


@enforce_domain({"x": (0.0, 1.0)}, for_each=True)
def repeats_a_tuple(x: float):
    return x * 2 if isinstance(x, tuple) else 2 * np.asarray(x)


def test_a_tuple_is_drawn():
    row = _rows(repeats_a_tuple)["for_each[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "x = (" in str(row.counterexample), row.counterexample


def test_a_series_is_drawn():
    pd = pytest.importorskip("pandas")

    @enforce_domain({"x": (0.0, 1.0)}, for_each=True)
    def sums_a_series(x: float):
        return x.sum() if isinstance(x, pd.Series) else 2 * np.asarray(x)
    row = _rows(sums_a_series)["for_each[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "dtype" in str(row.counterexample), row.counterexample


def test_the_check_is_not_declared_for_a_parameter_that_is_not_for_each():
    assert "for_each[x]" not in _rows(plain)


# the likeness row's record

def _held(fn, param="x"):
    row = _rows(fn)[f"excluded_outside_likeness[{param}]"]
    assert row.verdict == "proven", row
    return row.meta["mathema.likeness"]


def test_the_likeness_row_records_a_number_parameter():
    assert _held(plain) == {"admits": ["number"],
                            "coercions": [],
                            "exempt": ["NA", "NaT", "missing", "nan", "numpy NaT"]}


def test_the_likeness_row_records_a_for_each_parameter():
    assert _held(scale) == {"admits": ["number"],
                            "each_of": ["0-d or 1-d array", "AbstractVec",
                                        "Series", "list", "tuple"],
                            "coercions": [],
                            "exempt": ["NA", "NaT", "missing", "nan", "numpy NaT"]}


def test_the_likeness_row_records_a_mixed_domain():
    @enforce_domain({"x": frozenset({0.5, "auto"})})
    def step(x: float):
        return x
    assert _held(step) == {"admits": ["number", "text"],
                           "coercions": [],
                           "exempt": ["NA", "NaT", "missing", "nan", "numpy NaT"]}


def test_the_likeness_row_records_a_flag():
    @enforce_domain()
    def switch(b: bool):
        return b
    assert _held(switch, "b") == {"admits": ["flag"],
                                  "coercions": [],
                                  "exempt": ["NA", "NaT", "missing", "nan", "numpy NaT"]}
