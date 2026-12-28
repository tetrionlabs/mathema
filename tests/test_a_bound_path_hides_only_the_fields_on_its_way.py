# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A path a claim binds (`o.note.text`) takes over the missing value of
each field on its way (`o.note`), matched by whole dotted segments. A
field whose name only starts the bound path's next segment (`o.note`
beside a bound `o.notes`) is not on the way, and its missing value is
still counted under its own path.
"""
from dataclasses import dataclass
from typing import Optional

from mathema._missing_policy import keys_of


@dataclass
class Row:
    note: Optional[str]
    notes: Optional[str]


def test_a_field_whose_name_starts_a_bound_path_is_still_counted():
    keys = keys_of({"o": Row(None, None)}, {"o": ["o.notes"]})
    assert ("o.note", "absent", "null") in keys, keys
    assert ("o.notes", "absent", "null") in keys, keys


def test_a_field_on_the_way_to_a_bound_path_is_left_to_the_path():
    keys = keys_of({"o": Row(None, None)}, {"o": ["o.note.text"]})
    assert not any(k[0] == "o.note" for k in keys), keys
