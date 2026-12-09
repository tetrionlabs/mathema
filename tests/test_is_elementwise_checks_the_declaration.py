# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A parameter declared `elementwise` on `@enforce_domain` gets an
`is_elementwise[p]` row: one call on a collection gives, at each
position, what the call on that element alone gives. The probe draws
collections from the parameter's declared domain (the empty and the
one-element collection always, then longer ones) and falsifies with the
collection where the two differ, where the result is not a collection
of the same length, or where the call raises on the collection and not
on its elements. The `excluded_outside_likeness[p]` row records, as
data, the likenesses the guard admits for p and the coercions it takes."""
import math

import pytest

import mathema
from mathema import enforce_domain

np = pytest.importorskip("numpy")


@enforce_domain({"x": (0.0, 1.0)}, elementwise=True)
def scale(x: float):
    return 2 * np.asarray(x)


@enforce_domain({"x": (0.0, 1.0)}, elementwise=True)
def scale_by_repeating(x: float):
    return 2 * x


@enforce_domain({"x": (0.0, 1.0)}, elementwise=True)
def total(x: float):
    return np.sum(x)


@enforce_domain({"x": (0.0, 1.0)}, elementwise=True)
def demean(x: float):
    return np.asarray(x) - np.mean(x)


@enforce_domain({"x": (0.0, 1.0)}, elementwise=True)
def root(x: float):
    return math.sqrt(x)


@enforce_domain({"x": (0.0, 1.0)})
def plain(x: float):
    return 2 * x


def _rows(fn):
    return {p.name: p for p in mathema.check(fn, claims=[]).probes}


def test_a_truly_elementwise_function_holds():
    row = _rows(scale)["is_elementwise[x]"]
    assert row.verdict in ("holds", "proven"), (row.verdict, row.counterexample,
                                                row.note)


def test_the_draws_count_forced_and_generated_apart():
    row = _rows(scale)["is_elementwise[x]"]
    draws = row.meta["mathema.elementwise_draws"]
    assert set(draws) == {"forced", "generated"}
    assert draws["forced"] >= 2
    assert draws["generated"] >= 1


def test_a_sum_is_not_elementwise():
    row = _rows(total)["is_elementwise[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample


def test_demeaning_keeps_the_length_and_is_not_elementwise():
    row = _rows(demean)["is_elementwise[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.counterexample


def test_list_repetition_is_not_elementwise():
    row = _rows(scale_by_repeating)["is_elementwise[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "length" in str(row.counterexample)


def test_a_raise_on_the_collection_falsifies():
    row = _rows(root)["is_elementwise[x]"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert "raised" in str(row.counterexample)


def test_the_check_is_not_declared_for_a_parameter_that_is_not_elementwise():
    assert "is_elementwise[x]" not in _rows(plain)


# the likeness row's record

def _held(fn, param="x"):
    row = _rows(fn)[f"excluded_outside_likeness[{param}]"]
    assert row.verdict == "proven", row
    return row.meta["mathema.likeness"]


def test_the_likeness_row_records_a_number_parameter():
    assert _held(plain) == {"admits": ["number"],
                            "coercions": [["flag", "number"]]}


def test_the_likeness_row_records_an_elementwise_parameter():
    assert _held(scale) == {"admits": ["number", "sequence"],
                            "coercions": [["flag", "number"]]}


def test_the_likeness_row_records_a_mixed_domain():
    @enforce_domain({"x": frozenset({0.5, "auto"})})
    def step(x: float):
        return x
    assert _held(step) == {"admits": ["number", "text"],
                           "coercions": [["flag", "number"]]}


def test_the_likeness_row_records_a_flag():
    @enforce_domain()
    def switch(b: bool):
        return b
    assert _held(switch, "b") == {"admits": ["flag"],
                                  "coercions": [["number", "flag"]]}
