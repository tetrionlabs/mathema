# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A cached result changed by a caller, through a helper, an unpacking, a
container or an augmented assignment, is shared state. develop proves
these state safe and deterministic today; issue #29's design must not."""
import pytest

from mathema.conjecture import check_conjectures, claim
from tests.issue29 import round1, round2

CASES = [(round1, "mutates_via_helper"), (round1, "passes_cached_to_mutator"),
         (round2, "tuple_unpack"), (round2, "stored_on_local_dict"),
         (round2, "via_list_wrap"), (round2, "extend_via_iadd")]


@pytest.mark.parametrize("module, name", CASES, ids=[n for _m, n in CASES])
@pytest.mark.parametrize("law", ["is_state_safe(f)", "is_deterministic(f)"])
def test_a_changed_cached_result_is_never_proven(module, name, law):
    row = check_conjectures(getattr(module, name), [claim(law)])[0]
    assert row.verdict != "proven", (name, law, row.note)
