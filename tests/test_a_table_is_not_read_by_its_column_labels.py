# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Iterating a pandas DataFrame gives its column labels, not its
values, so `@enforce_domain` never judges a table by them: a table
given to a for_each number parameter, or to a sequence parameter
whose elements the domain bounds, is refused."""
import pytest

from mathema import enforce_domain
from mathema.authoring import DomainError

pd = pytest.importorskip("pandas")


@enforce_domain(domain={"x": (0, 1)}, for_each=True)
def each(x: float):
    return x


@enforce_domain(domain={"x": (0, 1)})
def listed(x: list[float]):
    return x


@enforce_domain(domain={"x": (0, 1)}, enforce_likeness=False)
def listed_unguarded(x: list[float]):
    return x


@pytest.mark.parametrize("f", [each, listed, listed_unguarded],
                         ids=["for_each", "sequence", "sequence, guard off"])
def test_a_table_whose_labels_lie_in_the_domain_is_refused(f):
    with pytest.raises(DomainError):
        f(pd.DataFrame({0: [5.0], 1: [7.0]}))


@pytest.mark.parametrize("f", [each, listed, listed_unguarded],
                         ids=["for_each", "sequence", "sequence, guard off"])
def test_a_table_whose_values_lie_in_the_domain_is_refused_too(f):
    with pytest.raises(DomainError):
        f(pd.DataFrame({0.5: [0.25]}))


@pytest.mark.parametrize("f", [each, listed], ids=["for_each", "sequence"])
def test_a_series_is_still_judged_by_its_values(f):
    assert list(f(pd.Series([0.25, 0.5]))) == [0.25, 0.5]
    with pytest.raises(DomainError, match="has element 0"):
        f(pd.Series([5.0]))
