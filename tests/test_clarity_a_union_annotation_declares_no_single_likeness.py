# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An annotation declares the likeness it names. A union whose members
share one likeness names that likeness; a union whose members have
several (`float | Unset`, `float | str`) names no single likeness, so it
declares none, and Optional still takes the likeness of what it wraps.
"""
from typing import Optional, Union

from mathema.scores.clarity.evidence import likeness_of_annotation


class Unset:
    """A sentinel class of no likeness of its own."""


def test_a_union_of_one_likeness_names_it():
    assert likeness_of_annotation(float | int) == "number"
    assert likeness_of_annotation(Union[int, float]) == "number"


def test_a_union_of_several_likenesses_names_none():
    assert likeness_of_annotation(float | Unset) is None
    assert likeness_of_annotation(Union[float, str]) is None
    assert likeness_of_annotation(Optional[Union[float, str]]) is None


def test_optional_takes_what_it_wraps():
    assert likeness_of_annotation(Optional[float]) == "number"
    assert likeness_of_annotation(float | None) == "number"
