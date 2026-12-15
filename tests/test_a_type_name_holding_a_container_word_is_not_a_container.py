# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""An annotation states a sequence when it names one: `list[float]`,
`Sequence[int]`, `npt.NDArray[np.float64]`, `frozenset[str]`, a
`FloatArray` alias. A type whose name only contains a container word
(`Settings` holds "set", `Playlist` holds "list", `Offset` holds "set")
states nothing by its name, and the body's use decides the kind. A
float parameter annotated with such an alias is read as the number it
is, so a claim over it is derived as for a plain `float`, and a record
parameter is never given an empty list as a value.
"""
from __future__ import annotations

import pytest

from mathema.analysis import annotation_kind
from mathema.conjecture import check_conjectures, claim

Offset = float


def shift(x: float, by: Offset) -> float:
    return x + by


def shift_plain(x: float, by: float) -> float:
    return x + by


@pytest.mark.parametrize("text", [
    "Settings", "Optional[Settings]", "Asset", "Offset", "Playlist",
    "Preset", "config.Settings", "Settings | None", "Checklist",
])
def test_a_name_holding_a_container_word_states_no_kind(text):
    assert annotation_kind(text.lower()) is None, text


@pytest.mark.parametrize("text", [
    "list[float]", "List[float]", "typing.List[int]", "Sequence[float]",
    "collections.abc.MutableSequence[int]", "Iterable[float]",
    "tuple[float, ...]", "set[int]", "frozenset[str]", "AbstractSet[int]",
    "np.ndarray", "npt.NDArray[np.float64]", "ArrayLike", "FloatArray",
    "Optional[list[float]]", "Union[list, None]", "list[Settings]",
])
def test_a_container_named_by_its_type_is_a_sequence(text):
    assert annotation_kind(text.lower()) == "sequence", text


def test_a_float_alias_named_with_a_container_word_is_derived_as_a_float():
    law = "for x in [0, 1], for by in [0, 1], f(x, by) >= x"
    (plain,) = check_conjectures(shift_plain, [claim(law)], float_companions=False)
    (alias,) = check_conjectures(shift, [claim(law)], float_companions=False)
    assert plain.verdict == "proven", (plain.verdict, plain.note)
    assert alias.verdict == plain.verdict, (alias.verdict, alias.note)
    assert "as a sequence" not in (alias.note or ""), alias.note
